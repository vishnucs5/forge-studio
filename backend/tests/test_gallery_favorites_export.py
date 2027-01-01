import io
import json
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from PIL import Image
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app import database as db_module
from app.config import settings
from app.database import Base, get_db
from app.main import app
from app.models.generation import GenerationRecord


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


async def _insert_record(
    session_maker,
    *,
    gen_id: str | None = None,
    mode: str = "txt2img",
    status: str = "completed",
    prompt: str = "Cinematic neon alley",
    negative_prompt: str = "blurry",
    model: str = "sd_xl_base_1.0.safetensors",
    width: int = 1024,
    height: int = 1024,
    steps: int = 28,
    cfg_scale: float = 6.5,
    sampler: str = "euler",
    seed: int = 12345,
    image_path: str | None = None,
    is_favorite: bool = False,
) -> GenerationRecord:
    rec = GenerationRecord(
        id=gen_id or str(uuid.uuid4()),
        mode=mode,
        status=status,
        prompt=prompt,
        negative_prompt=negative_prompt,
        model=model,
        width=width,
        height=height,
        steps=steps,
        cfg_scale=cfg_scale,
        sampler=sampler,
        seed=seed,
        image_path=image_path,
        is_favorite=is_favorite,
        created_at=datetime.now(timezone.utc),
    )
    async with session_maker() as session:
        session.add(rec)
        await session.commit()
        await session.refresh(rec)
    return rec


def _make_png(path: Path, color: tuple[int, int, int] = (24, 120, 210)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (64, 64), color=color)
    img.save(path, format="PNG")
    return path


@pytest.mark.asyncio
async def test_sqlite_migration_adds_is_favorite_column(tmp_path: Path, monkeypatch):
    """Verify init_db safely adds is_favorite to a legacy generations table without it."""
    db_file = tmp_path / "legacy_forge.db"
    legacy_url = f"sqlite+aiosqlite:///{db_file}"
    legacy_engine = create_async_engine(legacy_url, future=True)

    async with legacy_engine.begin() as conn:
        await conn.execute(
            text(
                """
                CREATE TABLE generations (
                    id VARCHAR(36) PRIMARY KEY,
                    mode VARCHAR(20) NOT NULL DEFAULT 'txt2img',
                    status VARCHAR(20) NOT NULL DEFAULT 'completed',
                    prompt TEXT NOT NULL,
                    negative_prompt TEXT NOT NULL DEFAULT '',
                    model VARCHAR(255) NOT NULL,
                    loras_json TEXT NOT NULL DEFAULT '[]',
                    width INTEGER NOT NULL DEFAULT 1024,
                    height INTEGER NOT NULL DEFAULT 1024,
                    steps INTEGER NOT NULL DEFAULT 28,
                    cfg_scale FLOAT NOT NULL DEFAULT 6.5,
                    sampler VARCHAR(50) NOT NULL DEFAULT 'euler',
                    denoise FLOAT NOT NULL DEFAULT 0.75,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
        )
        await conn.execute(
            text(
                "INSERT INTO generations (id, prompt, model) VALUES ('legacy-1', 'old prompt', 'sdxl.safetensors')"
            )
        )

    monkeypatch.setattr(db_module, "engine", legacy_engine)
    monkeypatch.setattr(settings, "DATABASE_URL", legacy_url)

    try:
        await db_module.init_db()
        # Running init_db a second time should remain idempotent
        await db_module.init_db()

        async with legacy_engine.begin() as conn:
            cols_res = await conn.execute(text("PRAGMA table_info(generations);"))
            col_names = [row[1] for row in cols_res.fetchall()]
            assert "is_favorite" in col_names

            row = (
                await conn.execute(
                    text("SELECT is_favorite FROM generations WHERE id = 'legacy-1'")
                )
            ).fetchone()
            assert row is not None
            assert bool(row[0]) is False
    finally:
        await legacy_engine.dispose()


@pytest.mark.asyncio
async def test_favorite_toggle_and_explicit_set(isolated_db):
    rec = await _insert_record(isolated_db, is_favorite=False)
    assert rec.to_dict()["is_favorite"] is False

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        # 1. Default response has is_favorite = False
        get_res = await ac.get(f"/api/generations/{rec.id}")
        assert get_res.status_code == 200
        assert get_res.json()["is_favorite"] is False

        # 2. PATCH with omitted body toggles False -> True
        patch_empty = await ac.patch(f"/api/generations/{rec.id}/favorite")
        assert patch_empty.status_code == 200
        assert patch_empty.json() == {"id": rec.id, "is_favorite": True}

        # 3. PATCH with {"is_favorite": null} toggles True -> False
        patch_null = await ac.patch(
            f"/api/generations/{rec.id}/favorite", json={"is_favorite": None}
        )
        assert patch_null.status_code == 200
        assert patch_null.json() == {"id": rec.id, "is_favorite": False}

        # 4. PATCH with {} toggles False -> True
        patch_empty_obj = await ac.patch(
            f"/api/generations/{rec.id}/favorite", json={}
        )
        assert patch_empty_obj.status_code == 200
        assert patch_empty_obj.json() == {"id": rec.id, "is_favorite": True}

        # 5. Explicit True stays True
        patch_true = await ac.patch(
            f"/api/generations/{rec.id}/favorite", json={"is_favorite": True}
        )
        assert patch_true.status_code == 200
        assert patch_true.json() == {"id": rec.id, "is_favorite": True}

        # 6. Explicit False sets False
        patch_false = await ac.patch(
            f"/api/generations/{rec.id}/favorite", json={"is_favorite": False}
        )
        assert patch_false.status_code == 200
        assert patch_false.json() == {"id": rec.id, "is_favorite": False}

        # 7. Non-existent job returns 404
        missing_res = await ac.patch("/api/generations/does-not-exist/favorite")
        assert missing_res.status_code == 404


@pytest.mark.asyncio
async def test_list_generations_favorites_only_filter(isolated_db):
    fav_txt = await _insert_record(
        isolated_db,
        mode="txt2img",
        prompt="Favorite Alpine Sunset",
        is_favorite=True,
    )
    fav_img = await _insert_record(
        isolated_db,
        mode="img2img",
        prompt="Favorite Brutalist Concrete",
        is_favorite=True,
    )
    normal_txt = await _insert_record(
        isolated_db,
        mode="txt2img",
        prompt="Regular Harbor Fog",
        is_favorite=False,
    )

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        all_res = await ac.get("/api/generations")
        assert all_res.status_code == 200
        all_ids = {item["id"] for item in all_res.json()}
        assert {fav_txt.id, fav_img.id, normal_txt.id}.issubset(all_ids)

        fav_res = await ac.get("/api/generations?favorites_only=true")
        assert fav_res.status_code == 200
        fav_items = fav_res.json()
        fav_ids = {item["id"] for item in fav_items}
        assert fav_ids == {fav_txt.id, fav_img.id}
        assert all(item["is_favorite"] is True for item in fav_items)

        # Combine favorites_only with mode and search filters
        filtered_res = await ac.get(
            "/api/generations?favorites_only=true&mode=img2img&search=Brutalist"
        )
        assert filtered_res.status_code == 200
        filtered_items = filtered_res.json()
        assert len(filtered_items) == 1
        assert filtered_items[0]["id"] == fav_img.id


@pytest.mark.asyncio
async def test_export_zip_bundles_pngs_and_manifest(isolated_db, tmp_path: Path):
    png1 = _make_png(tmp_path / "gen_one.png", color=(255, 60, 40))
    png2 = _make_png(tmp_path / "gen_two.png", color=(30, 180, 220))

    rec1 = await _insert_record(
        isolated_db,
        prompt="Golden hour architecture",
        negative_prompt="oversaturated",
        model="juggernautXL.safetensors",
        width=1024,
        height=768,
        steps=30,
        cfg_scale=7.0,
        sampler="dpmpp_2m",
        seed=424242,
        image_path=str(png1),
    )
    rec2 = await _insert_record(
        isolated_db,
        prompt="Minimalist ceramic studio",
        negative_prompt="noise",
        model="sd_xl_base_1.0.safetensors",
        width=896,
        height=1152,
        steps=24,
        cfg_scale=6.0,
        sampler="euler",
        seed=98765,
        image_path=str(png2),
    )
    missing_rec = await _insert_record(
        isolated_db,
        prompt="Missing file on disk",
        image_path=str(tmp_path / "deleted.png"),
    )

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        res = await ac.post(
            "/api/generations/export-zip",
            json={"generation_ids": [rec1.id, rec2.id, missing_rec.id]},
        )

    assert res.status_code == 200
    assert res.headers["content-type"].startswith("application/zip")
    assert (
        res.headers.get("content-disposition")
        == 'attachment; filename="forge_export.zip"'
    )

    with zipfile.ZipFile(io.BytesIO(res.content), "r") as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())
        assert names == {"gen_one.png", "gen_two.png", "manifest.json"}

        assert zf.read("gen_one.png") == png1.read_bytes()
        assert zf.read("gen_two.png") == png2.read_bytes()

        with Image.open(io.BytesIO(zf.read("gen_one.png"))) as img:
            assert img.size == (64, 64)

        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["count"] == 2
        items = {item["id"]: item for item in manifest["items"]}
        assert set(items.keys()) == {rec1.id, rec2.id}

        m1 = items[rec1.id]
        assert m1["filename"] == "gen_one.png"
        assert m1["prompt"] == "Golden hour architecture"
        assert m1["negative_prompt"] == "oversaturated"
        assert m1["seed"] == 424242
        assert m1["model"] == "juggernautXL.safetensors"
        assert m1["steps"] == 30
        assert m1["cfg_scale"] == 7.0
        assert m1["sampler"] == "dpmpp_2m"
        assert m1["dimensions"] == "1024x768"
        assert m1["created_at"] is not None


@pytest.mark.asyncio
async def test_export_zip_validation_and_empty_result_404(isolated_db, tmp_path: Path):
    # Two distinct records sharing the same file basename in different folders
    png_a = _make_png(tmp_path / "dir_a" / "shared.png", color=(10, 20, 30))
    png_b = _make_png(tmp_path / "dir_b" / "shared.png", color=(40, 50, 60))
    rec_a = await _insert_record(isolated_db, image_path=str(png_a))
    rec_b = await _insert_record(isolated_db, image_path=str(png_b))

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        # Empty list -> 422
        empty_res = await ac.post(
            "/api/generations/export-zip", json={"generation_ids": []}
        )
        assert empty_res.status_code == 422

        # > 50 items -> 422
        too_many_res = await ac.post(
            "/api/generations/export-zip",
            json={"generation_ids": [f"id-{i}" for i in range(51)]},
        )
        assert too_many_res.status_code == 422

        # Zero valid images found -> 404
        not_found_res = await ac.post(
            "/api/generations/export-zip",
            json={"generation_ids": ["nonexistent-id"]},
        )
        assert not_found_res.status_code == 404

        # Same basename deduplication inside ZIP
        dedup_res = await ac.post(
            "/api/generations/export-zip",
            json={"generation_ids": [rec_a.id, rec_b.id]},
        )
        assert dedup_res.status_code == 200
        with zipfile.ZipFile(io.BytesIO(dedup_res.content), "r") as zf:
            png_entries = [n for n in zf.namelist() if n.endswith(".png")]
            assert len(png_entries) == 2
            assert len(set(png_entries)) == 2
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            assert manifest["count"] == 2
