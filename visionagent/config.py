from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr

WEIGHTS_NAME = "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
WEIGHTS_URL = f"https://download.pytorch.org/models/{WEIGHTS_NAME}"
MODEL_ID = "ssdlite320-mobilenet-v3-large-coco"


class Endpoint(BaseModel):
    base_url: str = ""
    model: str = ""
    api_key: SecretStr = SecretStr("")
    input_rate: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    output_rate: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    thinking: bool = False

    @property
    def deepseek(self) -> bool:
        url = urlsplit(self.base_url)
        return url.scheme == 'https' and url.netloc.lower() == 'api.deepseek.com'

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.model)


class Settings(BaseModel):
    data_dir: Path = Path("var/data")
    weights: Path = Path("var/models") / WEIGHTS_NAME
    device: Literal["auto", "cpu", "cuda", "cuda-low", "remote"] = "auto"
    provider_mode: Literal["live", "test"] = "live"
    llm: Endpoint = Field(default_factory=Endpoint)
    vlm: Endpoint = Field(default_factory=Endpoint)
    provider_timeout: float = Field(default=60, gt=0, le=300)
    provider_retries: int = Field(default=2, ge=0, le=4)
    remote_model_url: str = ""
    remote_model_key: SecretStr = SecretStr("")
    upload_max_mb: int = Field(default=64, ge=1, le=512)
    cloud_images: bool = False
    max_cost_usd: float | None = Field(default=None, gt=0, le=100)
    vision_fp16: bool = False
    unload_after_task: bool = False
    scheduler_policy: Literal["no-cache", "lru", "resource-aware"] = "resource-aware"
    gpu_budget_mib: int = Field(default=4096, ge=256, le=65536)
    onnx_cpu: bool = False
    api_ledger: Path | None = None
    api_category: Literal['pilot', 'benchmark', 'ablation', 'debug'] = 'pilot'

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(Path(".env"))
        env = os.environ

        def endpoint(prefix: str) -> Endpoint:
            return Endpoint(
                base_url=env.get(f"{prefix}_BASE_URL", "").strip(),
                model=env.get(f"{prefix}_MODEL", "").strip(),
                api_key=SecretStr(env.get(f"{prefix}_API_KEY", "")),
                input_rate=env.get(f"{prefix}_INPUT_USD_PER_MILLION") or None,
                output_rate=env.get(f"{prefix}_OUTPUT_USD_PER_MILLION") or None,
                thinking=env.get(f"{prefix}_THINKING", "false"),
            )

        return cls(
            data_dir=env.get("DATA_DIR", "var/data"),
            weights=env.get("DETECTOR_WEIGHTS", f"var/models/{WEIGHTS_NAME}"),
            device=env.get("DEVICE", "auto"),
            provider_mode=env.get("PROVIDER_MODE", "live"),
            llm=endpoint("LLM"),
            vlm=endpoint("VLM"),
            provider_timeout=env.get("PROVIDER_TIMEOUT", "60"),
            provider_retries=env.get("PROVIDER_RETRIES", "2"),
            cloud_images=env.get("CLOUD_IMAGES", "false"),
            max_cost_usd=env.get("MAX_TASK_COST_USD") or None,
            vision_fp16=env.get("VISION_FP16","false"),
            scheduler_policy=env.get("VISION_SCHEDULER", "resource-aware"),
            gpu_budget_mib=env.get("VISION_GPU_BUDGET_MIB", "4096"),
            onnx_cpu=env.get("VISION_ONNX_CPU", "false"),
            unload_after_task=env.get("MODEL_UNLOAD_AFTER_TASK","false"),
            remote_model_url=env.get("REMOTE_MODEL_URL", "").strip(),
            remote_model_key=SecretStr(env.get("REMOTE_MODEL_KEY", "")),
            upload_max_mb=env.get("UPLOAD_MAX_MB", "64"),
        )
