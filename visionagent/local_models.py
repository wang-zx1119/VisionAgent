from collections import OrderedDict, deque
from dataclasses import asdict
from gc import collect
from threading import RLock
from time import perf_counter
from typing import Callable

from .catalog import MODELS, installed
from .models import ModelError, hardware
from .onnx_backend import load as load_onnx, path_for
from .profiling import measure
from .scheduler import PROFILE, inference_profile, mixed_precision

# Inference headroom estimates in MiB. Admission also checks driver-reported free memory.
HEADROOM = {"grounding-dino": 1664, "sam2": 768, "depth-anything": 704, "rt-detr": 896,
            "moge2": 1344, "mobilenet": 256, "keypoint-rcnn": 1024}
LOWER_RESOLUTION = {"grounding-dino", "depth-anything", "moge2"}


def build(name, folder):
    if name == "moge2":
        from moge.model.v2 import MoGeModel

        return MoGeModel.from_pretrained(folder / MODELS[name].files[0]), None
    if name in {"mobilenet", "keypoint-rcnn"}:
        import torch
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
        from torchvision.models.detection import keypointrcnn_resnet50_fpn

        if name == "mobilenet":
            model = mobilenet_v3_small(weights=None)
            processor = MobileNet_V3_Small_Weights.DEFAULT.transforms()
        else:
            model = keypointrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_keypoints=17,
                                              num_classes=2, min_size=480, max_size=800)
            processor = None
        model.load_state_dict(torch.load(folder / MODELS[name].files[0], weights_only=True, map_location="cpu"))
        return model, processor

    from transformers import (
        AutoImageProcessor, AutoModelForDepthEstimation, AutoModelForObjectDetection,
        AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor,
    )
    by_model = {
        "grounding-dino": (AutoModelForZeroShotObjectDetection, AutoProcessor),
        "sam2": (Sam2Model, Sam2Processor),
        "depth-anything": (AutoModelForDepthEstimation, AutoImageProcessor),
        "rt-detr": (AutoModelForObjectDetection, AutoImageProcessor),
    }
    model, processor = by_model[name]
    return (model.from_pretrained(folder, local_files_only=True, use_safetensors=True),
            processor.from_pretrained(folder, local_files_only=True))


class LocalModels:
    """Bounded model residency with serialized loads, inference and eviction."""

    def __init__(self, settings, release_detector: Callable):
        self.settings = settings
        self.root = settings.weights.parent
        self.release_detector = release_detector
        self.lock = RLock()
        self.residents = OrderedDict()
        self.resident_mib = {}
        self.telemetry: dict[str, dict] = {}
        self.errors: dict[str, str] = {}
        self.downloads: dict[str, dict] = {}
        self.history = deque(maxlen=80)
        self.active = None
        self.sam_features = None
        self.counters = {"hits": 0, "misses": 0, "evictions": 0, "oom": 0, "cpu_fallbacks": 0, "sam_feature_hits": 0}

    def list(self):
        devices = {name: device for name, device, _ in tuple(self.residents)}
        return [{**asdict(spec), "ready": installed(self.root, spec),
                 "weight_path": str(self.root / spec.id / spec.files[0]), "loaded_device": devices.get(spec.id),
                 "download": self.downloads.get(spec.id), "metrics": self.telemetry.get(spec.id),
                 "error": self.errors.get(spec.id)} for spec in MODELS.values()]

    def note(self, event, name, device, reason=None):
        self.history.append({"event": event, "model": name, "device": device, "reason": reason,
                             "at_ms": round(perf_counter() * 1000, 2)})

    def evict(self, key, reason):
        self.residents.pop(key)
        self.resident_mib.pop(key, None)
        if key[0] == "sam2":
            self.sam_features = None
        self.counters["evictions"] += 1
        self.note("eviction", key[0], key[1], reason)
        if key[1].startswith("cuda") and reason != "working set limit":
            import torch

            torch.cuda.empty_cache()

    def sam_image_features(self, signature, compute):
        if self.settings.scheduler_policy == "no-cache":
            return compute(), False
        if self.sam_features and self.sam_features[0] == signature:
            self.counters["sam_feature_hits"] += 1
            return self.sam_features[1], True
        self.sam_features = None
        features = compute()
        self.sam_features = (signature, features)
        return features, False

    def unload(self):
        if not self.lock.acquire(blocking=False):
            return False
        try:
            if self.active:
                return False
            for key in list(self.residents):
                self.evict(key, "explicit unload")
            return True
        finally:
            self.lock.release()

    @staticmethod
    def memory():
        try:
            import torch

            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                return {"free_mib": round(free / 1024**2, 1), "total_mib": round(total / 1024**2, 1),
                        "allocated_mib": round(torch.cuda.memory_allocated() / 1024**2, 1),
                        "reserved_mib": round(torch.cuda.memory_reserved() / 1024**2, 1),
                        "torch_peak_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1)}
        except (ImportError, OSError, RuntimeError):
            pass
        return None

    def snapshot(self):
        return {"policy": self.settings.scheduler_policy, "gpu_budget_mib": self.settings.gpu_budget_mib,
                "active": self.active, "counters": dict(self.counters), "memory": self.memory(),
                "events": list(self.history), "models": self.list()}

    def admit(self, name, preferred):
        policy = self.settings.scheduler_policy
        if not preferred.startswith("cuda") or policy != "resource-aware":
            return preferred
        required = HEADROOM[name]
        if PROFILE.get() == "fast" and name in LOWER_RESOLUTION:
            required = round(required * 0.8)
        if PROFILE.get() == "precise" and name in LOWER_RESOLUTION:
            required = round(required * 1.3)
        budget = self.settings.gpu_budget_mib
        if self.settings.device == "cuda-low":
            budget = min(budget, 2688)
        resident = self.resident_mib.get((name, preferred, None), 0)
        incremental = max(96, required - resident)
        for _ in range(len(self.residents) + 1):
            sample = self.memory()
            if sample:
                reusable = max(0, sample.get("reserved_mib", 0) - sample["allocated_mib"])
                if min(sample["free_mib"] - 320 + reusable, budget - sample["allocated_mib"]) >= incremental:
                    return preferred
            candidates = [key for key in self.residents if key[1] == preferred and key[0] != name]
            if not candidates:
                break
            # Keep frequently expensive reloads when an older, cheaper load can free headroom.
            victim = min(candidates[:3], key=lambda key: self.telemetry.get(key[0], {}).get("last_cold_ms", 0))
            self.evict(victim, "GPU headroom")
        return "cpu"

    def run(self, name, operation, device=None, *, onnx_shape=None):
        import torch

        spec = MODELS[name]
        if not installed(self.root, spec):
            raise ModelError(f"{spec.title} is not installed. Run python -m scripts.models {name}.")
        mode = device or self.settings.device
        preferred = "cuda:0" if mode in {"cuda-low", "cuda", "auto"} and hardware()["cuda"] else "cpu"
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        with self.lock:
            if self.settings.scheduler_policy == "no-cache":
                self.release_detector()
            selected = self.admit(name, preferred)
            if selected != preferred:
                self.release_detector()
                selected = self.admit(name, preferred)
            fallback = "GPU headroom" if selected != preferred else None
            requested = PROFILE.get()
            attempts = [(selected, requested)]
            if selected != "cpu":
                if requested != "fast" and name in LOWER_RESOLUTION:
                    attempts.append((selected, "fast"))
                attempts.append(("cpu", requested))
            try:
                for target, quality in attempts:
                    self.active = {"model": name, "device": target, "profile": quality}
                    try:
                        with inference_profile(quality):
                            path = path_for(self.root, name, onnx_shape) if onnx_shape and self.settings.onnx_cpu and target == "cpu" else None
                            result, metrics = self._run(name, operation, target, path if path and path.is_file() else None)
                    except torch.cuda.OutOfMemoryError as error:
                        if not target.startswith("cuda"):
                            raise
                        self.counters["oom"] += 1
                        self.note("oom", name, target, quality)
                        fallback = "CUDA out of memory"
                        # Tracebacks hold failed activations. Release them before the next allocation.
                        error.__traceback__ = None
                    else:
                        metrics.update(profile=quality, requested_profile=requested, fallback=fallback)
                        if target == "cpu" and preferred != "cpu":
                            self.counters["cpu_fallbacks"] += 1
                        self.telemetry[name] = metrics
                        self.errors.pop(name, None)
                        return result, dict(metrics)
                    for victim in [key for key in self.residents if key[1].startswith("cuda")]:
                        self.evict(victim, "OOM recovery")
                    collect()
                    torch.cuda.empty_cache()
                raise ModelError("Inference recovery exhausted.")
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                self.errors[name] = f"{type(error).__name__}: {str(error)[:300]}"
                raise ModelError(f"{spec.title} failed. {self.errors[name]}") from error
            finally:
                self.active = None
                if self.settings.scheduler_policy == "no-cache":
                    for victim in list(self.residents):
                        self.evict(victim, "no-cache policy")

    def _run(self, name, operation, device, onnx_model):
        import torch

        start = perf_counter()
        key = (name, device, onnx_model)
        cold = key not in self.residents
        self.counters["misses" if cold else "hits"] += 1
        gpu = device.startswith("cuda")
        self.note("miss" if cold else "hit", name, device)
        if cold:
            policy = self.settings.scheduler_policy
            same_device = [entry for entry in self.residents if entry[1] == device]
            if policy == "resource-aware":
                if len(same_device) >= (7 if gpu else 3):
                    self.evict(same_device[0], "working set limit")
            else:
                ceiling = 1 if policy == "no-cache" else 3
                while len(self.residents) >= ceiling:
                    self.evict(next(iter(self.residents)), "resident limit")
            initial_mib = torch.cuda.memory_allocated(device)/1024**2 if gpu else 0
            if onnx_model:
                self.residents[key] = load_onnx(onnx_model, name, self.root / name)
            else:
                with measure("model_init_ms"):
                    model, processor = build(name, self.root / name)
                with measure("weights_to_device_ms"):
                    self.residents[key] = model.eval().to(device), processor
            if gpu:
                self.resident_mib[key] = max(0, torch.cuda.memory_allocated(device)/1024**2 - initial_mib)
        self.residents.move_to_end(key)
        model, processor = self.residents[key]
        if gpu:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        loaded = perf_counter()
        half = mixed_precision(self.settings, device) and name in {"sam2", "depth-anything", "moge2"}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=half and name != "moge2"):
            output = operation(model, processor, device)
        if gpu:
            torch.cuda.synchronize(device)
        metrics = {
            "model": name, "version": MODELS[name].revision, "device": device, "cold": cold,
            "precision": "mixed-fp16" if half else "fp32", "backend": "onnx-cpu" if onnx_model else "pytorch",
            "load_ms": round((loaded - start) * 1000, 2) if cold else 0,
            "inference_ms": round((perf_counter() - loaded) * 1000, 2),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / 1024**2, 2) if gpu else None,
            "peak_reserved_mb": round(torch.cuda.max_memory_reserved(device) / 1024**2, 2) if gpu else None,
        }
        metrics["last_cold_ms"] = metrics["load_ms"] if cold else self.telemetry.get(name, {}).get("last_cold_ms", 0)
        return output, metrics
