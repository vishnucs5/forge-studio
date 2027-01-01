import asyncio
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.api.generations import active_tasks
from app.config import settings
from app.database import Base, get_db
from app.main import app
from app.models.generation import GenerationRecord
from app.schemas.batch import BatchGenerationRequest
from app.schemas.generation import GenerationRequest
from app.api.batch import _build_variation_request


@pytest_asyncio.fixture
async def isolated_db():
    """Provide an isolated in-memory SQLite database via FastAPI dependency override."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", future=True)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_maker = async_sessionmaker(
        engine, class_=AsyncSession, expire_on_commit=False
    )

    async def _override_get_db():
        async with session_maker() as session:
            yield session

    app.dependency_overrides[get_db] = _override_get_db
    try:
        yield session_maker
    finally:
        app.dependency_overrides.pop(get_db, None)
        await engine.dispose()


def _base_payload(**overrides) -> dict:
    payload = {
        "mode": "txt2img",
        "prompt": "Studio portrait with dramatic rim lighting",
        "negative_prompt": "blurry, deformed",
        "model": "sd_xl_base_1.0.safetensors",
        "width": 1024,
        "height": 1024,
        "steps": 24,
        "cfg_scale": 6.5,
        "sampler": "dpmpp_2m",
        "seed": 1000,
        "denoise": 1.0,
        "loras": [],
    }
    payload.update(overrides)
    return payload


# =====================================================================
# 1. Pure Unit Tests for Variation Builder & Schema Bounds
# =====================================================================


def test_build_variation_request_clamping_and_modes():
    base = GenerationRequest(**_base_payload(seed=42, cfg_scale=18.5, steps=74))

    # Seed sweep
    v0 = _build_variation_request(base, 42, 0, "seed", 1.0, 4)
    v2 = _build_variation_request(base, 42, 2, "seed", 1.0, 4)
    assert v0.seed == 42
    assert v2.seed == 44
    assert v2.cfg_scale == 18.5
    assert v2.steps == 74

    # CFG sweep clamps at 20.0
    c0 = _build_variation_request(base, 42, 0, "cfg", 1.2, 4)
    c1 = _build_variation_request(base, 42, 1, "cfg", 1.2, 4)
    c2 = _build_variation_request(base, 42, 2, "cfg", 1.2, 4)
    assert c0.seed == 42 and c1.seed == 42 and c2.seed == 42
    assert c0.cfg_scale == 18.5
    assert c1.cfg_scale == 19.7
    assert c2.cfg_scale == 20.0

    # Steps sweep clamps at 80
    s0 = _build_variation_request(base, 42, 0, "steps", 1.0, 4)
    s1 = _build_variation_request(base, 42, 1, "steps", 1.0, 4)
    s2 = _build_variation_request(base, 42, 2, "steps", 1.0, 4)
    assert s0.seed == 42 and s1.seed == 42 and s2.seed == 42
    assert s0.steps == 74
    assert s1.steps == 78
    assert s2.steps == 80


# =====================================================================
# 2. Batch Generation API Tests (Seed / CFG / Steps Sweeps)
# =====================================================================


@pytest.mark.asyncio
async def test_batch_seed_sweep_explicit_and_random_seed(isolated_db):
    async def noop_execute(*args, **kwargs):
        return None

    with patch("app.api.batch.execute_job", side_effect=noop_execute) as mock_exec:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            # Explicit seed
            res = await ac.post(
                "/api/batch/generate",
                json={
                    "base_request": _base_payload(seed=5000),
                    "count": 3,
                    "sweep_mode": "seed",
                },
            )
            assert res.status_code == 201
            data = res.json()
            assert data["batch_id"]
            assert data["count"] == 3
            assert data["sweep_mode"] == "seed"
            assert len(data["jobs"]) == 3
            assert [j["seed"] for j in data["jobs"]] == [5000, 5001, 5002]
            assert all(j["status"] == "queued" for j in data["jobs"])
            assert all(j["estimated_vram_mb"] and j["estimated_vram_mb"] > 0 for j in data["jobs"])
            assert len({j["generation_hash"] for j in data["jobs"]}) == 3

            # Allow scheduled noop tasks to finish cleanly
            await asyncio.sleep(0)
            assert mock_exec.call_count == 3

            # Random seed when base seed is None
            res_rand = await ac.post(
                "/api/batch/generate",
                json={
                    "base_request": _base_payload(seed=None),
                    "count": 4,
                    "sweep_mode": "seed",
                },
            )
            assert res_rand.status_code == 201
            rand_jobs = res_rand.json()["jobs"]
            assert len(rand_jobs) == 4
            base_seed = rand_jobs[0]["seed"]
            assert isinstance(base_seed, int) and 1 <= base_seed <= 2**31 - 1
            assert [j["seed"] for j in rand_jobs] == [
                base_seed,
                base_seed + 1,
                base_seed + 2,
                base_seed + 3,
            ]
            await asyncio.sleep(0)

    # Verify DB persistence
    async with isolated_db() as session:
        rows = (await session.execute(select(GenerationRecord))).scalars().all()
        assert len(rows) == 7

    # Clean up active_tasks references if any remained
    for j in data["jobs"] + rand_jobs:
        active_tasks.pop(j["id"], None)


@pytest.mark.asyncio
async def test_batch_cfg_sweep_shared_seed_and_clamping(isolated_db):
    async def noop_execute(*args, **kwargs):
        return None

    with patch("app.api.batch.execute_job", side_effect=noop_execute):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            res = await ac.post(
                "/api/batch/generate",
                json={
                    "base_request": _base_payload(seed=None, cfg_scale=17.5),
                    "count": 4,
                    "sweep_mode": "cfg",
                    "cfg_delta": 1.25,
                },
            )
            assert res.status_code == 201
            data = res.json()
            assert data["sweep_mode"] == "cfg"
            assert data["count"] == 4
            jobs = data["jobs"]
            seeds = {j["seed"] for j in jobs}
            assert len(seeds) == 1
            assert next(iter(seeds)) is not None
            assert [j["cfg_scale"] for j in jobs] == [17.5, 18.75, 20.0, 20.0]
            await asyncio.sleep(0)

    for j in jobs:
        active_tasks.pop(j["id"], None)


@pytest.mark.asyncio
async def test_batch_steps_sweep_shared_seed_and_clamping(isolated_db):
    async def noop_execute(*args, **kwargs):
        return None

    with patch("app.api.batch.execute_job", side_effect=noop_execute):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            res = await ac.post(
                "/api/batch/generate",
                json={
                    "base_request": _base_payload(seed=777, steps=68),
                    "count": 3,
                    "sweep_mode": "steps",
                    "steps_delta": 8,
                },
            )
            assert res.status_code == 201
            data = res.json()
            assert data["sweep_mode"] == "steps"
            jobs = data["jobs"]
            assert [j["seed"] for j in jobs] == [777, 777, 777]
            assert [j["steps"] for j in jobs] == [68, 76, 80]
            assert jobs[1]["estimated_duration_sec"] > jobs[0]["estimated_duration_sec"]
            await asyncio.sleep(0)

    for j in jobs:
        active_tasks.pop(j["id"], None)


@pytest.mark.asyncio
async def test_batch_registers_active_tasks(isolated_db):
    gate = asyncio.Event()

    async def gated_execute(job_id, *args, **kwargs):
        await gate.wait()

    with patch("app.api.batch.execute_job", side_effect=gated_execute):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as ac:
            res = await ac.post(
                "/api/batch/generate",
                json={
                    "base_request": _base_payload(seed=10),
                    "count": 2,
                    "sweep_mode": "seed",
                },
            )
            assert res.status_code == 201
            job_ids = [j["id"] for j in res.json()["jobs"]]
            for jid in job_ids:
                assert jid in active_tasks
                assert not active_tasks[jid].done()

            gate.set()
            await asyncio.gather(*(active_tasks[jid] for jid in job_ids))
            for jid in job_ids:
                active_tasks.pop(jid, None)


# =====================================================================
# 3. Batch Validation Bounds & Mode Requirements
# =====================================================================


@pytest.mark.asyncio
async def test_batch_validation_bounds(isolated_db):
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        # count out of range (0 and 5)
        r0 = await ac.post(
            "/api/batch/generate",
            json={"base_request": _base_payload(), "count": 0},
        )
        assert r0.status_code == 422

        r5 = await ac.post(
            "/api/batch/generate",
            json={"base_request": _base_payload(), "count": 5},
        )
        assert r5.status_code == 422

        # invalid sweep_mode
        r_mode = await ac.post(
            "/api/batch/generate",
            json={"base_request": _base_payload(), "sweep_mode": "denoise"},
        )
        assert r_mode.status_code == 422

        # cfg_delta out of [0.1, 5.0]
        r_cfg_low = await ac.post(
            "/api/batch/generate",
            json={"base_request": _base_payload(), "cfg_delta": 0.05},
        )
        assert r_cfg_low.status_code == 422

        r_cfg_high = await ac.post(
            "/api/batch/generate",
            json={"base_request": _base_payload(), "cfg_delta": 5.5},
        )
        assert r_cfg_high.status_code == 422

        # steps_delta out of [1, 20]
        r_steps_low = await ac.post(
            "/api/batch/generate",
            json={"base_request": _base_payload(), "steps_delta": 0},
        )
        assert r_steps_low.status_code == 422

        r_steps_high = await ac.post(
            "/api/batch/generate",
            json={"base_request": _base_payload(), "steps_delta": 21},
        )
        assert r_steps_high.status_code == 422

        # More than 2 LoRAs rejected
        r_loras = await ac.post(
            "/api/batch/generate",
            json={
                "base_request": _base_payload(
                    loras=[
                        {"name": "l1.safetensors", "strength": 0.5},
                        {"name": "l2.safetensors", "strength": 0.5},
                        {"name": "l3.safetensors", "strength": 0.5},
                    ]
                ),
                "count": 2,
            },
        )
        assert r_loras.status_code == 400
        assert "maximum 2 LoRAs" in r_loras.json()["detail"]

        # img2img missing source_image_id
        r_img2img = await ac.post(
            "/api/batch/generate",
            json={
                "base_request": _base_payload(mode="img2img", source_image_id=None),
                "count": 2,
            },
        )
        assert r_img2img.status_code == 400

        # inpaint missing mask_image_id
        r_inpaint = await ac.post(
            "/api/batch/generate",
            json={
                "base_request": _base_payload(
                    mode="inpaint",
                    source_image_id="missing.png",
                    mask_image_id=None,
                ),
                "count": 2,
            },
        )
        assert r_inpaint.status_code == 400

        # controlnet missing source_image_id and missing model
        r_cnet1 = await ac.post(
            "/api/batch/generate",
            json={
                "base_request": _base_payload(
                    mode="controlnet", source_image_id=None
                ),
                "count": 2,
            },
        )
        assert r_cnet1.status_code == 400


@pytest.mark.asyncio
async def test_batch_img2img_valid_source_file_hashes(isolated_db):
    test_file_id = f"test_batch_src_{uuid.uuid4().hex[:8]}.png"
    test_file_path = settings.uploads_path / test_file_id
    test_file_path.write_bytes(b"\x89PNG\r\n\x1a\nfake-image-bytes")

    async def noop_execute(*args, **kwargs):
        return None

    try:
        with patch("app.api.batch.execute_job", side_effect=noop_execute):
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as ac:
                res = await ac.post(
                    "/api/batch/generate",
                    json={
                        "base_request": _base_payload(
                            mode="img2img",
                            source_image_id=test_file_id,
                            seed=100,
                        ),
                        "count": 2,
                        "sweep_mode": "seed",
                    },
                )
                assert res.status_code == 201
                jobs = res.json()["jobs"]
                assert len(jobs) == 2
                for j in jobs:
                    assert j["mode"] == "img2img"
                    assert j["source_image_url"] == f"/data/uploads/{test_file_id}"
                    hashes = json.loads(j["asset_hashes_json"])
                    assert "source_image" in hashes
                    active_tasks.pop(j["id"], None)
                await asyncio.sleep(0)
    finally:
        if test_file_path.exists():
            test_file_path.unlink()


# =====================================================================
# 4. Analytics Summary Endpoint Tests
# =====================================================================


@pytest.mark.asyncio
async def test_analytics_summary_empty_db(isolated_db):
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        res = await ac.get("/api/analytics/summary")
    assert res.status_code == 200
    assert res.json() == {
        "total_generations": 0,
        "completed_count": 0,
        "failed_count": 0,
        "success_rate_pct": 0.0,
        "avg_duration_ms": 0.0,
        "top_model": None,
        "top_sampler": None,
        "mode_breakdown": {
            "txt2img": 0,
            "img2img": 0,
            "inpaint": 0,
            "controlnet": 0,
        },
        "avg_steps": 0.0,
    }


@pytest.mark.asyncio
async def test_analytics_summary_aggregation(isolated_db):
    now = datetime.now(timezone.utc)
    records = [
        GenerationRecord(
            id=str(uuid.uuid4()),
            mode="txt2img",
            status="completed",
            prompt="p1",
            model="sd_xl_base_1.0.safetensors",
            sampler="dpmpp_2m",
            steps=20,
            duration_ms=2000,
            created_at=now,
        ),
        GenerationRecord(
            id=str(uuid.uuid4()),
            mode="txt2img",
            status="completed",
            prompt="p2",
            model="sd_xl_base_1.0.safetensors",
            sampler="dpmpp_2m",
            steps=30,
            duration_ms=4000,
            created_at=now,
        ),
        GenerationRecord(
            id=str(uuid.uuid4()),
            mode="img2img",
            status="completed",
            prompt="p3",
            model="juggernautXL.safetensors",
            sampler="euler",
            steps=40,
            duration_ms=3000,
            created_at=now,
        ),
        GenerationRecord(
            id=str(uuid.uuid4()),
            mode="inpaint",
            status="failed",
            prompt="p4",
            model="sd_xl_base_1.0.safetensors",
            sampler="dpmpp_2m",
            steps=25,
            duration_ms=150,
            created_at=now,
        ),
        GenerationRecord(
            id=str(uuid.uuid4()),
            mode="controlnet",
            status="queued",
            prompt="p5",
            model="v1-5-pruned.safetensors",
            sampler="euler_ancestral",
            steps=35,
            duration_ms=None,
            created_at=now,
        ),
    ]

    async with isolated_db() as session:
        session.add_all(records)
        await session.commit()

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        res = await ac.get("/api/analytics/summary")

    assert res.status_code == 200
    data = res.json()
    assert data["total_generations"] == 5
    assert data["completed_count"] == 3
    assert data["failed_count"] == 1
    assert data["success_rate_pct"] == 75.0
    assert data["avg_duration_ms"] == 3000.0
    assert data["top_model"] == "sd_xl_base_1.0.safetensors"
    assert data["top_sampler"] == "dpmpp_2m"
    assert data["mode_breakdown"] == {
        "txt2img": 2,
        "img2img": 1,
        "inpaint": 1,
        "controlnet": 1,
    }
    assert data["avg_steps"] == 30.0


@pytest.mark.asyncio
async def test_analytics_summary_real_app_route_wiring():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        res = await ac.get("/api/analytics/summary")
    assert res.status_code == 200
    body = res.json()
    assert set(body.keys()) == {
        "total_generations",
        "completed_count",
        "failed_count",
        "success_rate_pct",
        "avg_duration_ms",
        "top_model",
        "top_sampler",
        "mode_breakdown",
        "avg_steps",
    }
