from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum


class ImageSize(str, Enum):
    SIZE_256 = "256x256"
    SIZE_512 = "512x512"
    SIZE_768 = "768x768"
    SIZE_1024 = "1024x1024"
    SIZE_1536 = "1536x1536"


class ResponseFormat(str, Enum):
    URL = "url"
    B64_JSON = "b64_json"


# OpenAI-compatible models
class OpenAIImageRequest(BaseModel):
    prompt: str = Field(..., description="Text description of desired image")
    model: str = Field(default="flux-schnell", description="Model to use")
    n: int = Field(default=1, ge=1, le=4, description="Number of images to generate")
    size: str = Field(default="1024x1024", description="Image size")
    response_format: str = Field(default="url", description="Response format: url or b64_json")
    quality: str = Field(default="standard", description="Quality: standard or hd")
    # FLUX-specific optionals
    steps: Optional[int] = Field(default=4, ge=1, le=50, description="Number of inference steps")
    guidance_scale: Optional[float] = Field(default=0.0, ge=0.0, le=20.0, description="Guidance scale")
    seed: Optional[int] = Field(default=None, description="Random seed for reproducibility")


class ImageData(BaseModel):
    url: Optional[str] = None
    b64_json: Optional[str] = None
    revised_prompt: Optional[str] = None


class OpenAIImageResponse(BaseModel):
    created: int
    data: List[ImageData]


# Native REST models
class NativeImageRequest(BaseModel):
    prompt: str = Field(..., description="Text description of desired image")
    negative_prompt: Optional[str] = Field(default=None, description="Negative prompt")
    width: int = Field(default=1024, ge=256, le=2048, description="Image width")
    height: int = Field(default=1024, ge=256, le=2048, description="Image height")
    steps: int = Field(default=4, ge=1, le=50, description="Number of inference steps")
    guidance_scale: float = Field(default=0.0, ge=0.0, le=20.0, description="Guidance scale")
    seed: Optional[int] = Field(default=None, description="Random seed")
    model: str = Field(default="flux-schnell", description="Model to use")


class NativeImageResponse(BaseModel):
    image_url: str
    seed: int
    model: str
    width: int
    height: int
    steps: int
    job_id: Optional[str] = None
    generation_time: Optional[float] = None


class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str = "open-webui"


class ModelsListResponse(BaseModel):
    object: str = "list"
    data: List[ModelInfo]

