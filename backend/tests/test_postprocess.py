import base64
import io
import json
import uuid
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image, ImageDraw
from PIL.PngImagePlugin import PngInfo

from app.config import settings
from app.database import async_session_maker
from app.main import app
from app.models.generation import GenerationRecord


def _make_sample_png_bytes(width: int = 128, height: int = 96, pnginfo: PngInfo | None = None) -> bytes:
    img = Image.new("RGB", (width, height), color=(24, 32, 48))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(10, 10), (width - 10, height - 10)], outline=(240, 180, 90), width=2)
    draw.line([(0, 0), (width, height)], fill=(120, 200, 220), width=2)
    buf = io.BytesIO()
    if pnginfo is not None:
        img.save(buf, format="PNG", pnginfo=pnginfo)
    else:
        img.save(buf, format="PNG")
    return buf.getvalue()


def _make_data_url(width: int = 120, height: int = 80) -> str:
    raw = _make_sample_png_bytes(width=width, height=height)
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


@pytest.mark.asyncio
async def test_upscale_validation_errors():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        # Neither generation_id nor image_data_url -> 400
        res = await ac.post("/api/postprocess/upscale", json={"scale_factor": 2.0})
        assert res.status_code == 400

        # Non-existent generation_id -> 404
        res_missing = await ac.post(
            "/api/postprocess/upscale",
            json={"generation_id": f"missing-{uuid.uuid4().hex}", "scale_factor": 2.0},
        )
        assert res_missing.status_code == 404

        # Invalid image_data_url -> 400
        res_bad_b64 = await ac.post(
            "/api/postprocess/upscale",
            json={"image_data_url": "data:image/png;base64,!!!not-base64!!!", "scale_factor": 2.0},
        )
        assert res_bad_b64.status_code == 400


@pytest.mark.asyncio
async def test_upscale_generation_with_missing_file_on_disk_returns_404():
    gen_id = str(uuid.uuid4())
    missing_path = settings.generated_path / f"nonexistent_{gen_id}.png"
    async with async_session_maker() as session:
        rec = GenerationRecord(
            id=gen_id,
            mode="txt2img",
            status="completed",
            image_path=str(missing_path),
            prompt="missing image test",
            negative_prompt="",
            model="sd_xl_base_1.0.safetensors",
            width=512,
            height=512,
            steps=20,
            cfg_scale=7.0,
            sampler="euler",
            seed=42,
        )
        session.add(rec)
        await session.commit()

    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            res = await ac.post(
                "/api/postprocess/upscale",
                json={"generation_id": gen_id, "scale_factor": 2.0},
            )
            assert res.status_code == 404
    finally:
        async with async_session_maker() as session:
            existing = await session.get(GenerationRecord, gen_id)
            if existing:
                await session.delete(existing)
                await session.commit()


@pytest.mark.asyncio
async def test_upscale_via_generation_id_preserves_metadata_and_aspect_ratio():
    gen_id = str(uuid.uuid4())
    src_path = settings.generated_path / f"test_src_{gen_id}.png"
    src_path.write_bytes(_make_sample_png_bytes(width=160, height=100))

    async with async_session_maker() as session:
        rec = GenerationRecord(
            id=gen_id,
            mode="txt2img",
            status="completed",
            image_path=str(src_path),
            prompt="cinematic alpine observatory at dusk",
            negative_prompt="blurry, watermark",
            model="sd_xl_base_1.0.safetensors",
            width=160,
            height=100,
            steps=30,
            cfg_scale=6.5,
            sampler="dpmpp_2m",
            seed=987654321,
        )
        session.add(rec)
        await session.commit()

    out_path: Path | None = None
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            res = await ac.post(
                "/api/postprocess/upscale",
                json={
                    "generation_id": gen_id,
                    "scale_factor": 2.5,
                    "method": "lanczos_sharpen",
                    "sharpen_amount": 1.2,
                },
            )
            assert res.status_code == 200
            body = res.json()
            assert body["original_width"] == 160
            assert body["original_height"] == 100
            assert body["width"] == 400
            assert body["height"] == 250
            assert body["scale_factor"] == 2.5
            assert body["method"] == "lanczos_sharpen"
            assert body["filename"].startswith("upscale_")
            assert body["filename"].endswith(".png")
            assert body["image_url"] == f"/data/generated/{body['filename']}"
            assert body["file_size_kb"] > 0

            out_path = settings.generated_path / body["filename"]
            assert out_path.exists()

            with Image.open(out_path) as out_img:
                assert out_img.size == (400, 250)
                assert "forge_upscaled" in out_img.info
                upscale_info = json.loads(out_img.info["forge_upscaled"])
                assert upscale_info["upscaled"] is True
                assert upscale_info["method"] == "lanczos_sharpen"

                assert "parameters" in out_img.info
                assert "cinematic alpine observatory at dusk" in out_img.info["parameters"]
                assert "Seed: 987654321" in out_img.info["parameters"]

                assert "forge_metadata" in out_img.info
                forge_meta = json.loads(out_img.info["forge_metadata"])
                assert forge_meta["generation_id"] == gen_id
                assert forge_meta["seed"] == 987654321

            # Inspect the upscaled PNG via /inspect-png round-trip
            inspect_res = await ac.post(
                "/api/postprocess/inspect-png",
                files={"file": (body["filename"], out_path.read_bytes(), "image/png")},
            )
            assert inspect_res.status_code == 200
            inspected = inspect_res.json()
            assert inspected["width"] == 400
            assert inspected["height"] == 250
            assert inspected["has_metadata"] is True
            assert inspected["prompt"] == "cinematic alpine observatory at dusk"
            assert inspected["negative_prompt"] == "blurry, watermark"
            assert inspected["seed"] == 987654321
            assert inspected["steps"] == 30
            assert inspected["sampler"] == "dpmpp_2m"
            assert inspected["cfg_scale"] == 6.5
            assert inspected["model"] == "sd_xl_base_1.0.safetensors"
            assert "forge_upscaled" in inspected["raw_chunks"]
    finally:
        if src_path.exists():
            src_path.unlink()
        if out_path and out_path.exists():
            out_path.unlink()
        async with async_session_maker() as session:
            existing = await session.get(GenerationRecord, gen_id)
            if existing:
                await session.delete(existing)
                await session.commit()


@pytest.mark.asyncio
async def test_upscale_via_data_url_methods_and_4096_cap():
    created_files: list[Path] = []
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            # Bicubic method
            res_bicubic = await ac.post(
                "/api/postprocess/upscale",
                json={
                    "image_data_url": _make_data_url(120, 80),
                    "scale_factor": 2.0,
                    "method": "bicubic",
                    "sharpen_amount": 0.0,
                },
            )
            assert res_bicubic.status_code == 200
            b_data = res_bicubic.json()
            assert b_data["width"] == 240
            assert b_data["height"] == 160
            assert b_data["method"] == "bicubic"
            created_files.append(settings.generated_path / b_data["filename"])

            # Crisp detail method
            res_crisp = await ac.post(
                "/api/postprocess/upscale",
                json={
                    "image_data_url": _make_data_url(100, 100),
                    "scale_factor": 1.5,
                    "method": "crisp_detail",
                    "sharpen_amount": 1.5,
                },
            )
            assert res_crisp.status_code == 200
            c_data = res_crisp.json()
            assert c_data["width"] == 150
            assert c_data["height"] == 150
            assert c_data["method"] == "crisp_detail"
            created_files.append(settings.generated_path / c_data["filename"])

            # Aspect-preserving 4096 cap check (2400x1200 * 2.0 -> 4096x2048)
            res_cap = await ac.post(
                "/api/postprocess/upscale",
                json={
                    "image_data_url": _make_data_url(2400, 1200),
                    "scale_factor": 2.0,
                    "method": "lanczos_sharpen",
                    "sharpen_amount": 0.5,
                },
            )
            assert res_cap.status_code == 200
            cap_data = res_cap.json()
            assert cap_data["width"] == 4096
            assert cap_data["height"] == 2048
            created_files.append(settings.generated_path / cap_data["filename"])
    finally:
        for f in created_files:
            if f.exists():
                f.unlink()


@pytest.mark.asyncio
async def test_inspect_png_comfyui_chunk():
    comfy_graph = {
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": 424242,
                "steps": 24,
                "cfg": 7.5,
                "sampler_name": "dpmpp_2m_sde",
                "positive": ["6", 0],
                "negative": ["7", 0],
                "model": ["4", 0],
                "latent_image": ["5", 0],
            },
        },
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "juggernautXL_v9.safetensors"},
        },
        "5": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": 1024, "height": 1024, "batch_size": 1},
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "brutalist concrete museum, golden hour lighting"},
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "lowres, overexposed, jpeg artifacts"},
        },
    }
    pnginfo = PngInfo()
    pnginfo.add_text("prompt", json.dumps(comfy_graph))
    png_bytes = _make_sample_png_bytes(width=128, height=128, pnginfo=pnginfo)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        res = await ac.post(
            "/api/postprocess/inspect-png",
            files={"file": ("comfy_sample.png", png_bytes, "image/png")},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["width"] == 128
        assert data["height"] == 128
        assert data["format"] == "PNG"
        assert data["has_metadata"] is True
        assert data["prompt"] == "brutalist concrete museum, golden hour lighting"
        assert data["negative_prompt"] == "lowres, overexposed, jpeg artifacts"
        assert data["model"] == "juggernautXL_v9.safetensors"
        assert data["steps"] == 24
        assert data["cfg_scale"] == 7.5
        assert data["sampler"] == "dpmpp_2m_sde"
        assert data["seed"] == 424242
        assert "prompt" in data["raw_chunks"]


@pytest.mark.asyncio
async def test_inspect_png_a1111_parameters_chunk():
    params = (
        "analog film photograph of a neon diner in rain\n"
        "Negative prompt: cartoon, 3d render, blurry\n"
        "Steps: 32, Sampler: Euler a, CFG scale: 5.5, Seed: 778899, Size: 832x1216, Model: dreamshaperXL"
    )
    pnginfo = PngInfo()
    pnginfo.add_text("parameters", params)
    png_bytes = _make_sample_png_bytes(width=64, height=96, pnginfo=pnginfo)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        res = await ac.post(
            "/api/postprocess/inspect-png",
            files={"file": ("a1111_sample.png", png_bytes, "image/png")},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["width"] == 64
        assert data["height"] == 96
        assert data["format"] == "PNG"
        assert data["has_metadata"] is True
        assert data["prompt"] == "analog film photograph of a neon diner in rain"
        assert data["negative_prompt"] == "cartoon, 3d render, blurry"
        assert data["steps"] == 32
        assert data["sampler"] == "Euler a"
        assert data["cfg_scale"] == 5.5
        assert data["seed"] == 778899
        assert data["model"] == "dreamshaperXL"
        assert "parameters" in data["raw_chunks"]


@pytest.mark.asyncio
async def test_inspect_png_plain_and_corrupt_files():
    plain_bytes = _make_sample_png_bytes(width=80, height=60, pnginfo=None)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        # Plain PNG without metadata
        res_plain = await ac.post(
            "/api/postprocess/inspect-png",
            files={"file": ("plain.png", plain_bytes, "image/png")},
        )
        assert res_plain.status_code == 200
        plain = res_plain.json()
        assert plain["width"] == 80
        assert plain["height"] == 60
        assert plain["format"] == "PNG"
        assert plain["has_metadata"] is False
        assert plain["prompt"] is None
        assert plain["negative_prompt"] is None
        assert plain["model"] is None
        assert plain["steps"] is None
        assert plain["cfg_scale"] is None
        assert plain["sampler"] is None
        assert plain["seed"] is None
        assert plain["raw_chunks"] == {}

        # Invalid / corrupt upload -> 400
        res_bad = await ac.post(
            "/api/postprocess/inspect-png",
            files={"file": ("corrupt.png", b"not-a-valid-png-payload", "image/png")},
        )
        assert res_bad.status_code == 400

        # Empty upload -> 400
        res_empty = await ac.post(
            "/api/postprocess/inspect-png",
            files={"file": ("empty.png", b"", "image/png")},
        )
        assert res_empty.status_code == 400
