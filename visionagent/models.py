from functools import lru_cache
from io import BytesIO
from threading import RLock
from time import perf_counter
from typing import Protocol

import httpx
from PIL import Image

from .config import MODEL_ID, Settings
from .contracts import DetectArgs, Detection, Detections


class ModelError(RuntimeError):
    pass


class ModelAdapter(Protocol):
    def predict(self, image: Image.Image, args: DetectArgs) -> Detections: ...
    def unload(self) -> None: ...


@lru_cache(maxsize=1)
def hardware() -> dict:
    import os
    import platform

    result = {"os": platform.platform(), "python": platform.python_version(),
              "cpu": platform.processor() or platform.machine(), "logical_cpus": os.cpu_count(),
              "torch": None, "cuda": False, "cuda_runtime": None, "gpus": []}
    try:
        import torch

        result.update(torch=torch.__version__, cuda=torch.cuda.is_available(), cuda_runtime=torch.version.cuda)
        if result["cuda"]:
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                result["gpus"].append({"index": index, "name": props.name,
                                       "memory_mb": round(props.total_memory / 1024**2)})
    except (ImportError, OSError, RuntimeError):
        pass
    return result


class TorchDetector:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = None
        self.actual_device = None

    @property
    def preferred_device(self) -> str:
        return "cuda:0" if self.settings.device != "cpu" and hardware()["cuda"] else "cpu"

    def unload(self) -> None:
        used_gpu = self.actual_device == "cuda:0"
        self.model = None
        self.actual_device = None
        if used_gpu:
            import torch

            torch.cuda.empty_cache()

    def _load(self, device: str):
        if not self.settings.weights.is_file():
            raise ModelError("Local detector weights are missing. Run python -m scripts.download_model.")
        try:
            import torch
            from torchvision.models.detection import ssdlite320_mobilenet_v3_large

            model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
            model.load_state_dict(torch.load(self.settings.weights, map_location="cpu", weights_only=True))
            self.model = model.eval().to(device)
            self.actual_device = device
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise ModelError(f"Could not load the detector on {device}. Check the torch wheels and weight file.") from exc

    def _predict(self, image: Image.Image, args: DetectArgs, device: str) -> Detections:
        import torch
        import torchvision
        from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights
        from torchvision.transforms.functional import pil_to_tensor

        if self.model is None or self.actual_device != device:
            self._load(device)
        gpu = device.startswith("cuda")
        if gpu:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        with torch.inference_mode():
            tensor = pil_to_tensor(image).to(device=device, dtype=torch.float32).div_(255)
            result = self.model([tensor])[0]
            boxes, scores, indices = (result[key].cpu().tolist() for key in ("boxes", "scores", "labels"))
        elapsed = (perf_counter() - start) * 1000
        peak = torch.cuda.max_memory_allocated(device) / 1024**2 if gpu else None
        detections = []
        for box, score, index in zip(boxes, scores, indices):
            label = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT.meta["categories"][index]
            if label in {"N/A", "__background__"} or score < args.threshold or (args.labels and label not in args.labels):
                continue
            x1, y1, x2, y2 = box
            bounded = (max(0, x1), max(0, y1), min(image.width, x2), min(image.height, y2))
            if bounded[0] < bounded[2] and bounded[1] < bounded[3]:
                detections.append(Detection(instance_id=len(detections) + 1, label=label,
                                            confidence=score, box=bounded))
            if len(detections) == args.max_detections:
                break
        return Detections(width=image.width, height=image.height, model=MODEL_ID,
                          version=f"COCO_V1 / torchvision {torchvision.__version__}", device=device,
                          inference_ms=round(elapsed, 2), peak_vram_mb=round(peak, 2) if peak is not None else None,
                          detections=detections)

    def predict(self, image: Image.Image, args: DetectArgs) -> Detections:
        device = self.actual_device or self.preferred_device
        try:
            import torch

            # Avoid oversubscribing a single-worker desktop, especially on hybrid CPUs.
            if torch.get_num_threads() > 4:
                torch.set_num_threads(4)
            try:
                return self._predict(image, args, device)
            except (ModelError, RuntimeError):
                if device == "cpu":
                    raise
                self.unload()
                torch.cuda.empty_cache()
                return self._predict(image, args, "cpu")
        except ModelError:
            raise
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise ModelError("Detector inference failed. Run the environment diagnostic.") from exc


class RemoteDetector:
    def __init__(self, settings: Settings):
        self.settings = settings

    def unload(self) -> None:
        pass

    def predict(self, image: Image.Image, args: DetectArgs) -> Detections:
        if not self.settings.remote_model_url:
            raise ModelError("REMOTE_MODEL_URL is required for remote detection.")
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=90)
        key = self.settings.remote_model_key.get_secret_value()
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        try:
            response = httpx.post(self.settings.remote_model_url, headers=headers,
                                  files={"image": ("image.jpg", buffer.getvalue(), "image/jpeg")},
                                  data={"options": args.model_dump_json(exclude={"artifact_id"})},
                                  timeout=min(self.settings.provider_timeout, 45))
            response.raise_for_status()
            result = Detections.model_validate_json(response.content)
            if (result.width, result.height) != image.size:
                raise ValueError("Remote image dimensions differ.")
            return result
        except (httpx.HTTPError, ValueError) as exc:
            raise ModelError("The remote detector was unavailable or returned invalid detections.") from exc


class Models:
    def __init__(self, settings: Settings):
        from .local_models import LocalModels

        self.settings = settings
        self.adapter: ModelAdapter = RemoteDetector(settings) if settings.device == "remote" else TorchDetector(settings)
        self.lock = RLock()
        self.extra = LocalModels(settings, self.unload)
        self.extra.lock = self.lock

    def predict(self, image: Image.Image, args: DetectArgs) -> Detections:
        with self.lock:
            policy = self.settings.scheduler_policy
            if policy == "no-cache":
                self.extra.unload()
            elif policy == "resource-aware" and self.settings.device not in {"cpu", "remote"}:
                memory = self.extra.memory()
                if memory and min(memory["free_mib"] - 320, self.settings.gpu_budget_mib - memory["allocated_mib"]) < 512:
                    self.extra.unload()
            try:
                return self.adapter.predict(image, args)
            finally:
                if policy == "no-cache":
                    self.adapter.unload()

    def unload(self) -> bool:
        if not self.lock.acquire(blocking=False):
            return False
        try:
            self.adapter.unload()
            return True
        finally:
            self.lock.release()

    def info(self) -> dict:
        local = isinstance(self.adapter, TorchDetector)
        return {"id": MODEL_ID if local else "remote-detector", "configured_device": self.settings.device,
                "selected_device": self.adapter.preferred_device if local else "remote",
                "loaded_device": self.adapter.actual_device if local else None,
                "ready": self.settings.weights.is_file() if local else bool(self.settings.remote_model_url)}
