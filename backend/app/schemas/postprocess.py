from typing import Literal
from pydantic import BaseModel, Field


class UpscaleRequest(BaseModel):
    generation_id: str | None = None
    image_data_url: str | None = None
    scale_factor: float = Field(default=2.0, ge=1.25, le=4.0)
    method: Literal["lanczos_sharpen", "bicubic", "crisp_detail"] = "lanczos_sharpen"
    sharpen_amount: float = Field(default=1.2, ge=0.0, le=3.0)


class UpscaleResponse(BaseModel):
    image_url: str
    filename: str
    original_width: int
    original_height: int
    width: int
    height: int
    scale_factor: float
    method: str
    file_size_kb: float


class PngInspectResponse(BaseModel):
    width: int
    height: int
    format: str
    has_metadata: bool
    prompt: str | None = None
    negative_prompt: str | None = None
    model: str | None = None
    steps: int | None = None
    cfg_scale: float | None = None
    sampler: str | None = None
    seed: int | None = None
    raw_chunks: dict[str, str] = Field(default_factory=dict)
