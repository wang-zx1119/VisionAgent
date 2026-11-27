import json
import platform
import shutil
import subprocess

from visionagent.config import Settings
from visionagent.models import Models, hardware
from visionagent.preferences import apply_persisted


def diagnostic() -> dict:
    settings = Settings.from_env()
    apply_persisted(settings)
    info = {"hardware": hardware(), "platform": platform.machine(),
            "detector": Models(settings).info(), "llm_configured": settings.llm.configured,
            "vlm_configured": settings.vlm.configured, "provider_mode": settings.provider_mode}
    nvidia = shutil.which("nvidia-smi")
    if nvidia:
        response = subprocess.run([nvidia, "--query-gpu=name,memory.total,driver_version",
                                   "--format=csv,noheader"], capture_output=True, text=True, timeout=8)
        info["nvidia_smi"] = response.stdout.strip().splitlines()
    return info


if __name__ == "__main__":
    print(json.dumps(diagnostic(), ensure_ascii=False, indent=2))
