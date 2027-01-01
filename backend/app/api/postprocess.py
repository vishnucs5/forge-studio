import base64
import binascii
import io
import json
import re
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from PIL import Image, ImageEnhance, ImageFilter
from PIL.PngImagePlugin import PngInfo
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_db
from app.models.generation import GenerationRecord
from app.schemas.postprocess import PngInspectResponse, UpscaleRequest, UpscaleResponse

router = APIRouter(prefix="/postprocess", tags=["Postprocess"])

MAX_UPSCALE_DIM = 4096

_RESAMPLE_METHODS = {
    "lanczos_sharpen": Image.Resampling.LANCZOS,
    "bicubic": Image.Resampling.BICUBIC,
    "crisp_detail": Image.Resampling.LANCZOS,
}


def _resolve_generation_image_path(image_path_str: str) -> Path | None:
    """Resolve a stored generation image path across absolute, base_dir, and generated_path locations."""
    raw = Path(image_path_str)
    candidates = [raw]
    if not raw.is_absolute():
        candidates.append(settings.base_dir / raw)
    candidates.append(settings.generated_path / raw.name)

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _decode_image_data_url(data_url: str) -> Image.Image:
    """Decode a base64 image data URL (or raw base64 payload) into a PIL Image."""
    payload = data_url.strip()
    if payload.startswith("data:"):
        if "," not in payload:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Malformed image_data_url: missing base64 comma separator.",
            )
        header, payload = payload.split(",", 1)
        if not header.lower().startswith("data:image/"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Malformed image_data_url: expected image MIME type.",
            )

    try:
        raw_bytes = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid base64 encoding in image_data_url.",
        ) from exc

    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.load()
        return img
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Decoded image_data_url is not a valid image.",
        ) from exc


def _compute_target_dimensions(orig_w: int, orig_h: int, scale_factor: float) -> tuple[int, int]:
    """Scale dimensions up to MAX_UPSCALE_DIM while preserving aspect ratio."""
    raw_w = max(1, int(orig_w * scale_factor))
    raw_h = max(1, int(orig_h * scale_factor))
    if raw_w <= MAX_UPSCALE_DIM and raw_h <= MAX_UPSCALE_DIM:
        return raw_w, raw_h

    cap_ratio = min(MAX_UPSCALE_DIM / raw_w, MAX_UPSCALE_DIM / raw_h)
    return (
        max(1, min(MAX_UPSCALE_DIM, int(raw_w * cap_ratio))),
        max(1, min(MAX_UPSCALE_DIM, int(raw_h * cap_ratio))),
    )


def _apply_sharpen_and_detail(
    img: Image.Image,
    method: str,
    sharpen_amount: float,
) -> Image.Image:
    """Apply UnsharpMask sharpening and optional crisp_detail contrast enhancement."""
    result = img
    if sharpen_amount > 0:
        if method == "crisp_detail":
            result = result.filter(
                ImageFilter.UnsharpMask(
                    radius=1.4,
                    percent=int(sharpen_amount * 130),
                    threshold=1,
                )
            )
        else:
            result = result.filter(
                ImageFilter.UnsharpMask(
                    radius=1.4,
                    percent=int(sharpen_amount * 100),
                    threshold=2,
                )
            )

    if method == "crisp_detail":
        if result.mode == "RGBA":
            rgb = ImageEnhance.Contrast(result.convert("RGB")).enhance(1.08)
            r, g, b = rgb.split()
            _, _, _, a = result.split()
            result = Image.merge("RGBA", (r, g, b, a))
        else:
            result = ImageEnhance.Contrast(result).enhance(1.08)

    return result


def _build_upscale_pnginfo(
    request: UpscaleRequest,
    orig_w: int,
    orig_h: int,
    target_w: int,
    target_h: int,
    record: GenerationRecord | None,
) -> PngInfo:
    """Build PNG text chunks recording upscale metadata and generation summary."""
    pnginfo = PngInfo()
    upscale_meta = {
        "upscaled": True,
        "method": request.method,
        "scale_factor": request.scale_factor,
        "sharpen_amount": request.sharpen_amount,
        "original_width": orig_w,
        "original_height": orig_h,
        "width": target_w,
        "height": target_h,
    }
    pnginfo.add_text("forge_upscaled", json.dumps(upscale_meta))

    if record is not None:
        neg_line = f"\nNegative prompt: {record.negative_prompt}" if record.negative_prompt else ""
        seed_val = record.seed if record.seed is not None else -1
        params_text = (
            f"{record.prompt}{neg_line}\n"
            f"Steps: {record.steps}, Sampler: {record.sampler}, CFG scale: {record.cfg_scale}, "
            f"Seed: {seed_val}, Size: {target_w}x{target_h}, Model: {record.model}"
        )
        pnginfo.add_text("parameters", params_text)

        forge_meta = {
            "generation_id": record.id,
            "prompt": record.prompt,
            "negative_prompt": record.negative_prompt or None,
            "model": record.model,
            "steps": record.steps,
            "sampler": record.sampler,
            "cfg_scale": record.cfg_scale,
            "seed": record.seed,
            "width": target_w,
            "height": target_h,
            "upscaled_from": {
                "width": orig_w,
                "height": orig_h,
                "scale_factor": request.scale_factor,
                "method": request.method,
            },
        }
        pnginfo.add_text("forge_metadata", json.dumps(forge_meta))

    return pnginfo


def _safe_int(val: Any) -> int | None:
    try:
        return int(val) if val is not None else None
    except (TypeError, ValueError):
        return None


def _safe_float(val: Any) -> float | None:
    try:
        return float(val) if val is not None else None
    except (TypeError, ValueError):
        return None


def _extract_comfy_clip_text(graph: dict[str, Any], node_ref: Any, visited: set[str] | None = None) -> str | None:
    """Resolve text from a linked ComfyUI CLIPTextEncode (or conditioning wrapper) node."""
    if not isinstance(node_ref, list) or not node_ref:
        return None
    node_id = str(node_ref[0])
    seen = visited if visited is not None else set()
    if node_id in seen:
        return None
    seen.add(node_id)

    node = graph.get(node_id)
    if not isinstance(node, dict):
        return None
    inputs = node.get("inputs") or {}
    if not isinstance(inputs, dict):
        return None

    class_type = str(node.get("class_type") or "")
    if "CLIPTextEncode" in class_type or "text" in inputs:
        for key in ("text", "text_g", "text_l"):
            val = inputs.get(key)
            if isinstance(val, str):
                return val

    for link_key in ("conditioning", "conditioning_1", "conditioning_to", "positive"):
        if link_key in inputs:
            nested = _extract_comfy_clip_text(graph, inputs[link_key], seen)
            if nested is not None:
                return nested
    return None


def _parse_comfyui_prompt(raw_prompt: str) -> dict[str, Any]:
    """Parse ComfyUI JSON prompt graph for prompt, sampler, checkpoint, and latent fields."""
    parsed: dict[str, Any] = {}
    try:
        graph = json.loads(raw_prompt)
    except (json.JSONDecodeError, TypeError):
        return parsed

    if not isinstance(graph, dict):
        return parsed

    # 1. Extract sampler settings and linked positive/negative prompts
    for node in graph.values():
        if not isinstance(node, dict):
            continue
        class_type = str(node.get("class_type") or "")
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, dict):
            continue

        if class_type in ("KSampler", "KSamplerAdvanced", "SamplerCustom"):
            if "steps" in inputs and "steps" not in parsed:
                parsed["steps"] = _safe_int(inputs.get("steps"))
            if "cfg" in inputs and "cfg_scale" not in parsed:
                parsed["cfg_scale"] = _safe_float(inputs.get("cfg"))
            if "sampler_name" in inputs and "sampler" not in parsed:
                sampler_val = inputs.get("sampler_name")
                if isinstance(sampler_val, str) and sampler_val:
                    parsed["sampler"] = sampler_val
            if "seed" not in parsed:
                seed_raw = inputs.get("seed", inputs.get("noise_seed"))
                parsed["seed"] = _safe_int(seed_raw)

            if "positive" in inputs and "prompt" not in parsed:
                pos_text = _extract_comfy_clip_text(graph, inputs.get("positive"))
                if pos_text:
                    parsed["prompt"] = pos_text
            if "negative" in inputs and "negative_prompt" not in parsed:
                neg_text = _extract_comfy_clip_text(graph, inputs.get("negative"))
                if neg_text:
                    parsed["negative_prompt"] = neg_text

        elif class_type in ("CheckpointLoaderSimple", "CheckpointLoader"):
            ckpt = inputs.get("ckpt_name")
            if isinstance(ckpt, str) and ckpt and "model" not in parsed:
                parsed["model"] = ckpt

        elif class_type == "EmptyLatentImage":
            w = _safe_int(inputs.get("width"))
            h = _safe_int(inputs.get("height"))
            if w and "latent_width" not in parsed:
                parsed["latent_width"] = w
            if h and "latent_height" not in parsed:
                parsed["latent_height"] = h

    # 2. Fallback for unlinked CLIPTextEncode nodes
    if "prompt" not in parsed or "negative_prompt" not in parsed:
        clip_texts: list[tuple[str, str]] = []
        for node in graph.values():
            if not isinstance(node, dict):
                continue
            class_type = str(node.get("class_type") or "")
            if "CLIPTextEncode" not in class_type:
                continue
            inputs = node.get("inputs") or {}
            text_val = inputs.get("text") or inputs.get("text_g") or inputs.get("text_l")
            if isinstance(text_val, str) and text_val:
                title = str((node.get("_meta") or {}).get("title") or "").lower()
                clip_texts.append((title, text_val))

        for title, text_val in clip_texts:
            if "negative" in title and "negative_prompt" not in parsed:
                parsed["negative_prompt"] = text_val
            elif "positive" in title and "prompt" not in parsed:
                parsed["prompt"] = text_val

        for _, text_val in clip_texts:
            if "prompt" not in parsed:
                parsed["prompt"] = text_val
            elif "negative_prompt" not in parsed and text_val != parsed.get("prompt"):
                parsed["negative_prompt"] = text_val

    return parsed


def _parse_a1111_parameters(params_text: str) -> dict[str, Any]:
    """Parse Automatic1111 / Forge `parameters` text chunk into structured fields."""
    parsed: dict[str, Any] = {}
    text = params_text.strip()
    if not text:
        return parsed

    lines = text.splitlines()
    settings_idx: int | None = None
    for idx in range(len(lines) - 1, -1, -1):
        line = lines[idx].strip()
        if re.search(r"\bSteps:\s*\d+", line) and (
            "Sampler:" in line or "CFG scale:" in line or "Seed:" in line
        ):
            settings_idx = idx
            break

    if settings_idx is not None:
        settings_line = lines[settings_idx].strip()
        body_text = "\n".join(lines[:settings_idx]).strip()
        pairs = re.findall(r"([A-Za-z0-9_ ]+?):\s*([^,]+)(?:,|$)", settings_line)
        kv = {k.strip().lower(): v.strip() for k, v in pairs}

        if "steps" in kv:
            parsed["steps"] = _safe_int(kv["steps"])
        if "sampler" in kv and kv["sampler"]:
            parsed["sampler"] = kv["sampler"]
        if "cfg scale" in kv:
            parsed["cfg_scale"] = _safe_float(kv["cfg scale"])
        if "seed" in kv:
            parsed["seed"] = _safe_int(kv["seed"])
        if "model" in kv and kv["model"]:
            parsed["model"] = kv["model"]
    else:
        body_text = text

    if body_text:
        neg_match = re.search(r"(?:^|\n)Negative prompt:\s*", body_text)
        if neg_match:
            pos_part = body_text[:neg_match.start()].strip()
            neg_part = body_text[neg_match.end():].strip()
            if pos_part:
                parsed["prompt"] = pos_part
            if neg_part:
                parsed["negative_prompt"] = neg_part
        else:
            parsed["prompt"] = body_text

    return parsed


def _parse_forge_metadata(raw_meta: str) -> dict[str, Any]:
    """Parse Forge JSON metadata chunk."""
    parsed: dict[str, Any] = {}
    try:
        data = json.loads(raw_meta)
    except (json.JSONDecodeError, TypeError):
        return parsed
    if not isinstance(data, dict):
        return parsed

    if isinstance(data.get("prompt"), str) and data["prompt"]:
        parsed["prompt"] = data["prompt"]
    if isinstance(data.get("negative_prompt"), str) and data["negative_prompt"]:
        parsed["negative_prompt"] = data["negative_prompt"]
    if isinstance(data.get("model"), str) and data["model"]:
        parsed["model"] = data["model"]
    if "steps" in data:
        parsed["steps"] = _safe_int(data.get("steps"))
    if "cfg_scale" in data:
        parsed["cfg_scale"] = _safe_float(data.get("cfg_scale"))
    if isinstance(data.get("sampler"), str) and data["sampler"]:
        parsed["sampler"] = data["sampler"]
    if "seed" in data:
        parsed["seed"] = _safe_int(data.get("seed"))
    return parsed


@router.post("/upscale", response_model=UpscaleResponse)
async def upscale_image(
    request: UpscaleRequest,
    db: AsyncSession = Depends(get_db),
):
    """Upscale an existing generation or base64 image data URL using PIL."""
    gen_id = request.generation_id.strip() if request.generation_id else ""
    data_url = request.image_data_url.strip() if request.image_data_url else ""

    if not gen_id and not data_url:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Either generation_id or image_data_url must be provided.",
        )

    record: GenerationRecord | None = None
    if gen_id:
        result = await db.execute(select(GenerationRecord).where(GenerationRecord.id == gen_id))
        record = result.scalar_one_or_none()
        if not record:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Generation '{gen_id}' not found.",
            )
        if not record.image_path:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Generation '{gen_id}' has no output image.",
            )
        resolved_path = _resolve_generation_image_path(record.image_path)
        if not resolved_path:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Source image file missing on disk.",
            )
        try:
            with Image.open(resolved_path) as opened:
                opened.load()
                src_img = opened.copy()
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Source image on disk is invalid or corrupt.",
            ) from exc
    else:
        src_img = _decode_image_data_url(data_url)

    orig_w, orig_h = src_img.size
    if orig_w <= 0 or orig_h <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Source image has invalid dimensions.",
        )

    if src_img.mode in ("P", "LA"):
        work_img = src_img.convert("RGBA")
    elif src_img.mode not in ("RGB", "RGBA", "L"):
        work_img = src_img.convert("RGB")
    else:
        work_img = src_img

    target_w, target_h = _compute_target_dimensions(orig_w, orig_h, request.scale_factor)
    upscaled = work_img.resize((target_w, target_h), resample=_RESAMPLE_METHODS[request.method])
    upscaled = _apply_sharpen_and_detail(upscaled, request.method, request.sharpen_amount)

    pnginfo = _build_upscale_pnginfo(
        request=request,
        orig_w=orig_w,
        orig_h=orig_h,
        target_w=target_w,
        target_h=target_h,
        record=record,
    )

    filename = f"upscale_{uuid.uuid4().hex[:10]}.png"
    output_path = settings.generated_path / filename
    upscaled.save(output_path, format="PNG", pnginfo=pnginfo)
    file_size_kb = round(output_path.stat().st_size / 1024.0, 2)

    return UpscaleResponse(
        image_url=f"/data/generated/{filename}",
        filename=filename,
        original_width=orig_w,
        original_height=orig_h,
        width=target_w,
        height=target_h,
        scale_factor=request.scale_factor,
        method=request.method,
        file_size_kb=file_size_kb,
    )


@router.post("/inspect-png", response_model=PngInspectResponse)
async def inspect_png_metadata(file: UploadFile = File(...)):
    """Extract and parse ComfyUI, A1111/Forge, and raw PNG text chunk metadata."""
    content = await file.read()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    try:
        with Image.open(io.BytesIO(content)) as verify_img:
            verify_img.verify()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or corrupt image file.",
        ) from exc

    try:
        with Image.open(io.BytesIO(content)) as img:
            width, height = img.size
            img_format = img.format or "UNKNOWN"
            raw_chunks: dict[str, str] = {}
            for key, value in img.info.items():
                if isinstance(value, str):
                    raw_chunks[str(key)] = value
                elif isinstance(value, bytes):
                    try:
                        raw_chunks[str(key)] = value.decode("utf-8")
                    except UnicodeDecodeError:
                        pass
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to inspect image metadata.",
        ) from exc

    merged: dict[str, Any] = {}
    if "forge_metadata" in raw_chunks:
        merged.update({k: v for k, v in _parse_forge_metadata(raw_chunks["forge_metadata"]).items() if v is not None})

    if "parameters" in raw_chunks:
        for k, v in _parse_a1111_parameters(raw_chunks["parameters"]).items():
            if v is not None and k not in merged:
                merged[k] = v

    if "prompt" in raw_chunks:
        for k, v in _parse_comfyui_prompt(raw_chunks["prompt"]).items():
            if v is not None and k not in merged:
                merged[k] = v

    has_metadata = bool(raw_chunks) or any(
        merged.get(field) is not None
        for field in ("prompt", "negative_prompt", "model", "steps", "cfg_scale", "sampler", "seed")
    )

    return PngInspectResponse(
        width=width,
        height=height,
        format=img_format,
        has_metadata=has_metadata,
        prompt=merged.get("prompt"),
        negative_prompt=merged.get("negative_prompt"),
        model=merged.get("model"),
        steps=merged.get("steps"),
        cfg_scale=merged.get("cfg_scale"),
        sampler=merged.get("sampler"),
        seed=merged.get("seed"),
        raw_chunks=raw_chunks,
    )
