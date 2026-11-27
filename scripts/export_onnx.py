"""Export audited CPU parity fixtures and benchmark identical preprocessed tensors."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from visionagent.catalog import MODELS, installed
from visionagent.config import Settings
from visionagent.local_models import build
from visionagent.onnx_backend import DEPTH_SIZE, path_for, session_for


def sample(call, repetitions, warmups):
    for _ in range(warmups):
        call()
    durations = []
    for _ in range(repetitions):
        start = perf_counter()
        result = call()
        durations.append(round((perf_counter() - start) * 1000, 3))
    return result, {"ms": durations, "p50_ms": round(float(np.percentile(durations, 50)), 3),
                    "p95_ms": round(float(np.percentile(durations, 95)), 3)}


def verify(name, root, image, profile, provider, repetitions):
    import onnx
    import onnxruntime as ort
    import torch
    from types import SimpleNamespace

    class DepthHead(torch.nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone

        def forward(self, value):
            return self.backbone(pixel_values=value).predicted_depth

    if not installed(root, MODELS[name]):
        raise ValueError(f"Install {name} before export.")
    torch.set_num_threads(4)
    start = perf_counter()
    model, processor = build(name, root / name)
    model.eval()
    load_ms = (perf_counter() - start) * 1000
    if name == "depth-anything":
        edge = DEPTH_SIZE[profile]
        value = processor(images=image, size={"height": edge, "width": edge}, return_tensors="pt").pixel_values
        model = DepthHead(model)
    else:
        value = processor(image).unsqueeze(0)
    path = path_for(root, name, value.shape[-2:])
    # Avoid treating an interrupted export as an installed variant.
    temporary = path.with_suffix(".onnx.tmp")
    try:
        with torch.inference_mode():
            torch.onnx.export(model, (value,), temporary, input_names=["pixel_values"], output_names=["output"],
                              dynamo=False, opset_version=17)
        onnx.checker.check_model(str(temporary), full_check=True)
        start = perf_counter()
        session = session_for(temporary, provider)
        ort_load_ms = (perf_counter() - start) * 1000
        feed = {"pixel_values": value.numpy()}
        with torch.inference_mode():
            pytorch, torch_stats = sample(lambda: model(value).float().numpy(), repetitions, 2)
        optimized, ort_stats = sample(lambda: session.run(None, feed)[0], repetitions, 2)
        delta = np.abs(pytorch - optimized)
        tolerance = {"rtol": 0.005, "atol": 0.006}
        np.testing.assert_allclose(pytorch, optimized, **tolerance)
        agreement = {}
        if name == "mobilenet":
            torch_top5 = np.argsort(pytorch[0])[-5:][::-1]
            ort_top5 = np.argsort(optimized[0])[-5:][::-1]
            np.testing.assert_array_equal(torch_top5, ort_top5)
            agreement["top5_imagenet_indices"] = torch_top5.tolist()
        else:
            values = []
            for raw in (pytorch, optimized):
                aligned = processor.post_process_depth_estimation(
                    SimpleNamespace(predicted_depth=torch.from_numpy(raw)), target_sizes=[(image.height, image.width)]
                )[0]["predicted_depth"].numpy()
                values.append(aligned)
            np.testing.assert_allclose(*values, **tolerance)
            agreement = {"aligned_shape": list(values[0].shape),
                         "aligned_mae": float(np.abs(values[0]-values[1]).mean())}
        del session
        temporary.replace(path)
        return {"model": name, "revision": MODELS[name].revision, "opset": 17, "source_size": list(image.size),
                "input_shape": list(value.shape), "dtype": "float32", "providers_available": ort.get_available_providers(),
                "provider": provider, "max_abs_error": float(delta.max()), "mae": float(delta.mean()),
                "agreement": agreement, "pytorch_cpu": {**torch_stats, "load_ms": round(load_ms, 3)},
                "onnx": {**ort_stats, "load_ms": round(ort_load_ms, 3)}, "bytes": path.stat().st_size}
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", choices=("mobilenet", "depth-anything"))
    parser.add_argument("--image", type=Path, default=Path("var/fixtures/room.jpg"))
    parser.add_argument("--output", type=Path, default=Path("var/step3-onnx.json"))
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument("--profile", choices=tuple(DEPTH_SIZE), default="balanced")
    parser.add_argument("--repetitions", type=int, default=8)
    args = parser.parse_args()
    if not 2 <= args.repetitions <= 50:
        parser.error("Use 2–50 timed repetitions.")
    with Image.open(args.image) as image:
        image = image.convert("RGB")
    evidence = []
    for name in args.models:
        record = verify(name, Settings.from_env().weights.parent, image, args.profile, args.provider, args.repetitions)
        evidence.append(record)
        print(json.dumps(record), flush=True)
        args.output.write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
