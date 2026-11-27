"""Measure model-forward and transfer paths with identical FP32 inputs."""
import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from visionagent.config import Settings
from visionagent.local_models import build
from visionagent.media import open_image
from visionagent.models import hardware
from visionagent.onnx_backend import path_for


def samples(call, warmup, count):
    for _ in range(warmup):
        call()
    times = []
    for _ in range(count):
        started = perf_counter()
        result = call()
        times.append(round(1000 * (perf_counter() - started), 4))
    return result, stats(times)


def stats(times):
    return {"n": len(times), "mean_ms": round(float(np.mean(times)), 3), "p50_ms": round(float(np.median(times)), 3),
            "p95_ms": round(float(np.percentile(times, 95)), 3), "std_ms": round(float(np.std(times)), 3),
            "min_ms": min(times), "max_ms": max(times), "samples_ms": times}


def torch_path(model, value, device, warmup, count):
    import torch

    gpu = device == "cuda"
    mark = perf_counter()
    model = model.to(device).eval()
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    hardware_ms = (perf_counter() - mark) * 1000

    def forward():
        return model(value.to(device)).cpu().numpy()

    with torch.inference_mode():
        result, timing = samples(forward, warmup, count)
    info = {"transfer_and_forward": timing, "move_and_ready_ms": round(hardware_ms, 3)}
    if gpu:
        info["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated()/2**20, 2)
        info["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved()/2**20, 2)
        model.to("cpu")
        torch.cuda.empty_cache()
    return result, info


def ort_path(path, value, ep, expected, warmup, count):
    import onnxruntime as ort
    import torch

    if ep not in ort.get_available_providers():
        raise RuntimeError(f"Execution provider unavailable: {ep}")
    gpu = ep == "CUDAExecutionProvider"
    inputs = {"pixel_values": value.numpy()}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.enable_profiling = True
    with TemporaryDirectory(prefix="va-ort-profile-") as directory:
        options.profile_file_prefix = str(Path(directory)/"trace")
        chosen = [(ep, {"use_tf32": "0", "cudnn_conv_use_max_workspace": "0"})] if gpu else [ep]
        probe = ort.InferenceSession(str(path), options, providers=chosen)
        probe.run(None, inputs)
        profile = json.loads(Path(probe.end_profiling()).read_bytes())
        providers = Counter(item["args"]["provider"] for item in profile if "provider" in item.get("args", {}))
        del probe
    if gpu and not providers.get(ep):
        raise RuntimeError("No CUDA kernel was observed in the ONNX profiling trace.")
    options.enable_profiling = False
    start = perf_counter()
    session = ort.InferenceSession(str(path), options, providers=chosen)
    runtime_ms = (perf_counter()-start)*1000
    result, timing = samples(lambda: session.run(None, inputs)[0], warmup, count)
    np.testing.assert_allclose(result, expected, rtol=0.005, atol=0.006)
    info = {"transfer_and_forward": timing, "session_load_ms": round(runtime_ms, 3),
            "executed_provider_kernels": dict(providers), "max_abs_difference": float(np.max(np.abs(result-expected))),
            "top5_equal": np.array_equal(np.argsort(result[0])[-5:], np.argsort(expected[0])[-5:])}
    if not info["top5_equal"]:
        raise AssertionError("ONNX top-five labels changed")
    if gpu:
        src = value.cuda().contiguous()
        dst = torch.empty(tuple(result.shape), device="cuda")
        binding = session.io_binding()
        binding.bind_input("pixel_values", "cuda", 0, np.float32, tuple(src.shape), src.data_ptr())
        binding.bind_output(session.get_outputs()[0].name, "cuda", 0, np.float32, tuple(dst.shape), dst.data_ptr())

        def bound():
            session.run_with_iobinding(binding)
            torch.cuda.synchronize()

        _, info["device_bound_forward"] = samples(bound, warmup, count)
        np.testing.assert_allclose(dst.cpu().numpy(), expected, rtol=0.005, atol=0.006)
        free, total = torch.cuda.mem_get_info()
        info["device_memory_after_mib"] = round((total-free)/2**20, 2)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("var/step4/inference.json"))
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--require-ort-cuda", action="store_true")
    args = parser.parse_args()
    if not 20 <= args.repeats <= 100:
        parser.error("Use 20–100 timed repetitions.")
    import onnxruntime as ort
    import torch

    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    root = Settings.from_env().weights.parent
    started = perf_counter()
    model, processor = build("mobilenet", root/"mobilenet")
    torch_load_ms = (perf_counter()-started)*1000
    image = open_image(Path("var/fixtures/room.jpg"))
    value = processor(image).unsqueeze(0)
    onnx_path = path_for(root, "mobilenet", value.shape[-2:])
    warmup = 10
    evidence = {"schema": 1, "model": "mobilenet", "revision": "IMAGENET1K_V1", "warmups": warmup, "hardware": hardware(),
                "input_shape": list(value.shape), "dtype": "fp32", "torch_load_ms": round(torch_load_ms, 3),
                "ort_version": ort.__version__, "variants": {}}
    expected, evidence["variants"]["torch_cpu"] = torch_path(model, value, "cpu", warmup, args.repeats)
    if torch.cuda.is_available():
        current, evidence["variants"]["torch_cuda"] = torch_path(model, value, "cuda", warmup, args.repeats)
        np.testing.assert_allclose(current, expected, rtol=0.005, atol=0.006)
    evidence["variants"]["ort_cpu"] = ort_path(onnx_path, value, "CPUExecutionProvider", expected, warmup, args.repeats)
    try:
        evidence["variants"]["ort_cuda"] = ort_path(onnx_path, value, "CUDAExecutionProvider", expected, warmup, args.repeats)
    except (ValueError, RuntimeError) as exc:
        evidence["variants"]["ort_cuda"] = {"blocked": str(exc)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8")
    print({key: row.get("transfer_and_forward", {}).get("p50_ms", row.get("blocked"))
           for key, row in evidence["variants"].items()})
    if args.require_ort_cuda and "blocked" in evidence["variants"]["ort_cuda"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
