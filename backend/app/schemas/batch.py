from typing import Literal
from pydantic import BaseModel, Field

from app.schemas.generation import GenerationRequest, GenerationResponse


class BatchGenerationRequest(BaseModel):
    base_request: GenerationRequest
    count: int = Field(default=2, ge=1, le=4)
    sweep_mode: Literal["seed", "cfg", "steps"] = "seed"
    cfg_delta: float = Field(default=1.0, ge=0.1, le=5.0)
    steps_delta: int = Field(default=4, ge=1, le=20)


class BatchGenerationResponse(BaseModel):
    batch_id: str
    count: int
    sweep_mode: Literal["seed", "cfg", "steps"]
    jobs: list[GenerationResponse]


class AnalyticsSummaryResponse(BaseModel):
    total_generations: int
    completed_count: int
    failed_count: int
    success_rate_pct: float
    avg_duration_ms: float
    top_model: str | None = None
    top_sampler: str | None = None
    mode_breakdown: dict[str, int]
    avg_steps: float
