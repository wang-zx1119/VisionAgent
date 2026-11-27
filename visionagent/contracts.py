from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ArtifactId = str


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    artifact_id: ArtifactId = Field(pattern=r"^[0-9a-f]{32}$")


class TransformArgs(Arguments):
    width: int | None = Field(default=None, ge=1, le=4096)
    height: int | None = Field(default=None, ge=1, le=4096)
    crop: tuple[int, int, int, int] | None = Field(
        default=None, description="Optional [left, top, right, bottom] pixel bounds."
    )
    grayscale: bool = False


class DetectArgs(Arguments):
    labels: list[str] = Field(default_factory=list, max_length=80)
    threshold: float = Field(default=0.35, ge=0.05, le=1.0)
    max_detections: int = Field(default=100, ge=1, le=100)


class FrameArgs(Arguments):
    seconds: float | None = Field(default=None, ge=0, le=86400)
    frame: int | None = Field(default=None, ge=0, le=10_000_000)

    @model_validator(mode="after")
    def one_position(self) -> "FrameArgs":
        if self.seconds is not None and self.frame is not None:
            raise ValueError("Provide either seconds or frame.")
        return self


class Detection(BaseModel):
    instance_id: int = Field(ge=1)
    label: str = Field(min_length=1, max_length=100)
    confidence: float = Field(ge=0, le=1)
    box: tuple[float, float, float, float]
    box_normalized: tuple[float, float, float, float] | None = None
    mask_artifact_id: ArtifactId | None = None


class Detections(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    coordinates: Literal["xyxy_pixels_top_left"] = "xyxy_pixels_top_left"
    model: str
    version: str
    device: str
    inference_ms: float = Field(ge=0)
    peak_vram_mb: float | None = Field(default=None, ge=0)
    detections: list[Detection] = Field(max_length=100)

    @model_validator(mode="after")
    def valid_boxes(self) -> "Detections":
        if len({row.instance_id for row in self.detections}) != len(self.detections):
            raise ValueError("Detection instance IDs must be unique.")
        for row in self.detections:
            x1, y1, x2, y2 = row.box
            if not (0 <= x1 < x2 <= self.width and 0 <= y1 < y2 <= self.height):
                raise ValueError("Detection box lies outside the source image.")
            row.box_normalized = (x1/self.width, y1/self.height, x2/self.width, y2/self.height)
        return self


class DetectionResult(Detections):
    counts: dict[str, int]
    total: int
    source_artifact_id: ArtifactId
    threshold: float
    labels: list[str]

    @model_validator(mode="after")
    def consistent_counts(self) -> "DetectionResult":
        if self.total != len(self.detections) or self.counts != dict(Counter(row.label for row in self.detections)):
            raise ValueError("Detection totals do not match the instances.")
        return self


class ToolResult(BaseModel):
    kind: Literal["metadata", "image", "detections", "frame", "report", "mask", "depth", "point_cloud", "table",
                  "video", "inspection", "dataset"]
    data: dict
    artifacts: list[dict] = Field(default_factory=list)
