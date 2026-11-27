import argparse
import json
from pathlib import Path

from visionagent.config import Settings
from visionagent.contracts import DetectArgs
from visionagent.media import open_image
from visionagent.models import Models, hardware


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure warmed inference on this machine.")
    parser.add_argument("--image", type=Path, default=Path("examples/sample.jpg"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    settings = Settings.from_env()
    image = open_image(args.image)
    inputs = DetectArgs(artifact_id="0" * 32)
    results = {}
    devices = ["cpu"]
    if hardware()["cuda"]:
        devices.append("cuda-low")
    elif args.require_cuda:
        raise SystemExit("CUDA requested for acceptance, but unavailable.")
    for mode in devices:
        model = Models(settings.model_copy(update={"device": mode}))
        first = model.predict(image, inputs)
        samples = [model.predict(image, inputs) for _ in range(3)]
        output = samples[-1]
        if mode == "cuda-low" and not output.device.startswith("cuda"):
            raise SystemExit("CUDA inference fell back to CPU.")
        model.unload()
        results[mode] = {"first_forward_ms": first.inference_ms,
                         "warm_samples_ms": [result.inference_ms for result in samples],
                         **output.model_dump(mode="json")}
    evidence = {"hardware": hardware(), "model_input_dimensions": [320, 320], "results": results}
    data = json.dumps(evidence, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
