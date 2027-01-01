import asyncio
import hashlib
import json
import random
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.generations import active_tasks, execute_job, record_to_response
from app.config import settings
from app.database import get_db
from app.models.generation import GenerationRecord
from app.schemas.batch import (
    AnalyticsSummaryResponse,
    BatchGenerationRequest,
    BatchGenerationResponse,
)
from app.schemas.generation import GenerationRequest
from app.services.comfyui_client import ComfyUIClient
from app.services.gpu_safety import gpu_safety_manager
from app.services.queue_scheduler import queue_scheduler

router = APIRouter(tags=["Batch & Analytics"])


async def _validate_base_request(base: GenerationRequest) -> tuple[str | None, str | None]:
    """Validate LoRA limit, mode-specific source/mask images, and ControlNet availability."""
    if len(base.loras) > 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="MVP allows maximum 2 LoRAs per generation to guarantee stability.",
        )

    source_path: str | None = None
    mask_path: str | None = None

    if base.mode == "img2img":
        if not base.source_image_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="A source image is required for Image-to-Image mode.",
            )
        candidate = settings.uploads_path / base.source_image_id
        if not candidate.exists():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Source image '{base.source_image_id}' not found in uploads directory.",
            )
        source_path = str(candidate)

    elif base.mode == "inpaint":
        if not base.source_image_id or not base.mask_image_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Inpainting requires both a source image and a painted mask.",
            )
        src_cand = settings.uploads_path / base.source_image_id
        if not src_cand.exists():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Source image '{base.source_image_id}' not found in uploads directory.",
            )
        mask_cand = settings.uploads_path / base.mask_image_id
        if not mask_cand.exists():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Mask image '{base.mask_image_id}' not found in uploads directory.",
            )
        source_path = str(src_cand)
        mask_path = str(mask_cand)

    elif base.mode == "controlnet":
        if not base.source_image_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="A source image is required for ControlNet mode.",
            )
        candidate = settings.uploads_path / base.source_image_id
        if not candidate.exists():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Source image '{base.source_image_id}' not found in uploads directory.",
            )
        source_path = str(candidate)

        comfy_client = ComfyUIClient()
        available_cnet = await comfy_client.get_controlnet_models()
        avail_names = [m.filename for m in available_cnet]
        if not base.controlnet_model or base.controlnet_model not in avail_names:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "ControlNet model unavailable — place a controlnet model "
                    "(e.g. control_v11p_sd15_canny.safetensors) in ComfyUI/models/controlnet/ "
                    "to enable ControlNet generation."
                ),
            )

    return source_path, mask_path


def _build_variation_request(
    base: GenerationRequest,
    base_seed: int,
    index: int,
    sweep_mode: str,
    cfg_delta: float,
    steps_delta: int,
) -> GenerationRequest:
    """Create a parameter-varied GenerationRequest for variation index i."""
    if sweep_mode == "seed":
        return base.model_copy(update={"seed": base_seed + index})
    if sweep_mode == "cfg":
        varied_cfg = min(20.0, max(1.0, round(base.cfg_scale + index * cfg_delta, 2)))
        return base.model_copy(update={"seed": base_seed, "cfg_scale": varied_cfg})
    # sweep_mode == "steps"
    varied_steps = min(80, max(1, base.steps + index * steps_delta))
    return base.model_copy(update={"seed": base_seed, "steps": varied_steps})


def _compute_asset_hashes_json(source_path: str | None, mask_path: str | None) -> str:
    asset_hashes: dict[str, str] = {}
    if source_path and Path(source_path).exists():
        try:
            with open(source_path, "rb") as f:
                asset_hashes["source_image"] = hashlib.sha256(f.read()).hexdigest()
        except Exception:
            pass
    if mask_path and Path(mask_path).exists():
        try:
            with open(mask_path, "rb") as f:
                asset_hashes["mask_image"] = hashlib.sha256(f.read()).hexdigest()
        except Exception:
            pass
    return json.dumps(asset_hashes)


@router.post(
    "/batch/generate",
    response_model=BatchGenerationResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_batch_generation(
    request: BatchGenerationRequest,
    db: AsyncSession = Depends(get_db),
):
    base = request.base_request
    source_path, mask_path = await _validate_base_request(base)

    base_seed = base.seed if base.seed is not None else random.randint(1, 2**31 - 1)
    asset_hashes_json = _compute_asset_hashes_json(source_path, mask_path)
    loras_dump = [l.model_dump() for l in base.loras]
    loras_json = json.dumps(loras_dump)

    gpu_status_data = None
    try:
        gpu_status_data = gpu_safety_manager.get_status()  # type: ignore[attr-defined]
    except Exception:
        pass

    records: list[GenerationRecord] = []
    pending_tasks: list[tuple[str, GenerationRequest]] = []
    base_time = datetime.now(timezone.utc)

    for i in range(request.count):
        var_req = _build_variation_request(
            base=base,
            base_seed=base_seed,
            index=i,
            sweep_mode=request.sweep_mode,
            cfg_delta=request.cfg_delta,
            steps_delta=request.steps_delta,
        )

        gen_hash = queue_scheduler.compute_generation_hash(
            mode=var_req.mode,
            prompt=var_req.prompt,
            negative_prompt=var_req.negative_prompt,
            model=var_req.model,
            width=var_req.width,
            height=var_req.height,
            steps=var_req.steps,
            cfg_scale=var_req.cfg_scale,
            sampler=var_req.sampler,
            seed=var_req.seed,
            denoise=var_req.denoise,
            loras_json=loras_dump,
            controlnet_type=var_req.controlnet_type,
        )

        est_vram, est_dur = queue_scheduler.estimate_resources(
            model=var_req.model,
            width=var_req.width,
            height=var_req.height,
            steps=var_req.steps,
            loras_count=len(var_req.loras),
            has_controlnet=bool(var_req.controlnet_type or var_req.controlnet_model),
        )

        settings_snapshot = {
            "mode": var_req.mode,
            "prompt": var_req.prompt,
            "negative_prompt": var_req.negative_prompt,
            "model": var_req.model,
            "width": var_req.width,
            "height": var_req.height,
            "steps": var_req.steps,
            "cfg_scale": var_req.cfg_scale,
            "sampler": var_req.sampler,
            "seed": var_req.seed,
            "denoise": var_req.denoise,
            "loras": loras_dump,
            "controlnet_type": var_req.controlnet_type,
            "controlnet_model": var_req.controlnet_model,
            "controlnet_strength": var_req.controlnet_strength,
            "controlnet_start_percent": var_req.controlnet_start_percent,
            "controlnet_end_percent": var_req.controlnet_end_percent,
            "controlnet_preprocessor": var_req.controlnet_preprocessor,
            "preset_name": var_req.preset_name,
            "preset_version": var_req.preset_version,
        }
        settings_snapshot_json = json.dumps(settings_snapshot)
        workflow_graph_hash = hashlib.sha256(
            settings_snapshot_json.encode("utf-8")
        ).hexdigest()

        gpu_telemetry: dict = {
            "estimated_vram_mb": est_vram,
            "estimated_duration_sec": est_dur,
        }
        if gpu_status_data:
            gpu_telemetry["vram_usage"] = gpu_status_data
        gpu_telemetry_snapshot_json = json.dumps(gpu_telemetry)

        job_id = str(uuid.uuid4())
        record = GenerationRecord(
            id=job_id,
            mode=var_req.mode,
            status="queued",
            priority=var_req.priority,
            estimated_vram_mb=est_vram,
            estimated_duration_sec=est_dur,
            client_request_id=var_req.client_request_id,
            generation_hash=gen_hash,
            retry_count=0,
            preset_name=var_req.preset_name,
            preset_version=var_req.preset_version,
            settings_snapshot_json=settings_snapshot_json,
            gpu_telemetry_snapshot_json=gpu_telemetry_snapshot_json,
            workflow_graph_hash=workflow_graph_hash,
            asset_hashes_json=asset_hashes_json,
            source_image_path=source_path,
            mask_image_path=mask_path,
            prompt=var_req.prompt,
            negative_prompt=var_req.negative_prompt,
            model=var_req.model,
            loras_json=loras_json,
            width=var_req.width,
            height=var_req.height,
            steps=var_req.steps,
            cfg_scale=var_req.cfg_scale,
            sampler=var_req.sampler,
            seed=var_req.seed,
            denoise=var_req.denoise,
            controlnet_type=var_req.controlnet_type,
            controlnet_model=var_req.controlnet_model,
            controlnet_strength=var_req.controlnet_strength,
            controlnet_start_percent=var_req.controlnet_start_percent,
            controlnet_end_percent=var_req.controlnet_end_percent,
            controlnet_preprocessor=var_req.controlnet_preprocessor,
            created_at=base_time + timedelta(microseconds=i),
        )
        db.add(record)
        records.append(record)
        pending_tasks.append((job_id, var_req))

    await db.commit()
    for record in records:
        await db.refresh(record)

    for job_id, var_req in pending_tasks:
        task = asyncio.create_task(execute_job(job_id, var_req, source_path, mask_path))
        active_tasks[job_id] = task

    return BatchGenerationResponse(
        batch_id=str(uuid.uuid4()),
        count=len(records),
        sweep_mode=request.sweep_mode,
        jobs=[record_to_response(rec) for rec in records],
    )


@router.get("/analytics/summary", response_model=AnalyticsSummaryResponse)
async def get_analytics_summary(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(GenerationRecord))
    records = result.scalars().all()

    total_generations = len(records)
    completed_count = sum(1 for r in records if r.status == "completed")
    failed_count = sum(1 for r in records if r.status == "failed")

    terminal_count = completed_count + failed_count
    success_rate_pct = (
        round((completed_count / terminal_count) * 100.0, 1)
        if terminal_count > 0
        else 0.0
    )

    completed_durations = [
        r.duration_ms
        for r in records
        if r.status == "completed" and r.duration_ms is not None
    ]
    durations = (
        completed_durations
        if completed_durations
        else [r.duration_ms for r in records if r.duration_ms is not None]
    )
    avg_duration_ms = round(sum(durations) / len(durations), 1) if durations else 0.0

    model_counts = Counter(r.model for r in records if r.model)
    top_model = model_counts.most_common(1)[0][0] if model_counts else None

    sampler_counts = Counter(r.sampler for r in records if r.sampler)
    top_sampler = sampler_counts.most_common(1)[0][0] if sampler_counts else None

    mode_breakdown = {
        "txt2img": 0,
        "img2img": 0,
        "inpaint": 0,
        "controlnet": 0,
    }
    for r in records:
        if r.mode in mode_breakdown:
            mode_breakdown[r.mode] += 1

    steps_values = [r.steps for r in records if r.steps is not None]
    avg_steps = (
        round(sum(steps_values) / len(steps_values), 1) if steps_values else 0.0
    )

    return AnalyticsSummaryResponse(
        total_generations=total_generations,
        completed_count=completed_count,
        failed_count=failed_count,
        success_rate_pct=success_rate_pct,
        avg_duration_ms=avg_duration_ms,
        top_model=top_model,
        top_sampler=top_sampler,
        mode_breakdown=mode_breakdown,
        avg_steps=avg_steps,
    )
