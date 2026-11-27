"""Compare relative-depth profiles against three Middlebury 2014 disparity maps."""
import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import httpx
import numpy as np

from visionagent.config import Settings
from visionagent.media import open_image
from visionagent.models import Models, hardware
from visionagent.onnx_backend import DEPTH_SIZE
from visionagent.scheduler import inference_profile

ROOT = "https://vision.middlebury.edu/stereo/data/scenes2014/datasets/"
SCENES = ("Motorcycle-perfect", "Piano-perfect", "Adirondack-perfect")
FILES = ("im0.png", "disp0.pfm", "calib.txt")


def prepare(directory):
    def download(item):
        scene, name = item
        path = directory/scene/name
        if not path.is_file():
            response = httpx.get(f"{ROOT}{scene}/{name}", timeout=120, follow_redirects=True)
            response.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(download, [(scene, name) for scene in SCENES for name in FILES]))


def read_disparity(path):
    # Middlebury stores disparity in pixels in the PFM samples. The signed header
    # gives the byte order. OpenCV additionally rescales these samples by ~255.
    with path.open("rb") as stream:
        if stream.readline().strip() != b"Pf":
            raise ValueError("Expected a grayscale PFM disparity map.")
        width, height = map(int, stream.readline().split())
        scale = float(stream.readline())
        if not (0 < width <= 10000 and 0 < height <= 10000 and np.isfinite(scale) and scale != 0):
            raise ValueError("Invalid disparity dimensions or byte order.")
        samples = np.fromfile(stream, dtype="<f4" if scale < 0 else ">f4", count=width*height+1)
    if samples.size != width*height:
        raise ValueError("PFM disparity length does not match its dimensions.")
    return samples.reshape(height, width)[::-1].copy()


def source(path):
    image = open_image(path/"im0.png")
    image.thumbnail((1280, 1280))
    disparity = read_disparity(path/"disp0.pfm")
    text = (path/"calib.txt").read_text()
    focal = float(re.search(r"cam0=\[([0-9.]+)", text)[1])
    doffs = float(re.search(r"doffs=([0-9.]+)", text)[1])
    baseline = float(re.search(r"baseline=([0-9.]+)", text)[1])/1000
    inv = (disparity + doffs)/(focal * baseline)
    valid = (np.isfinite(disparity) & (disparity > 0) & (inv > 0)).astype(np.uint8)
    return image, cv2.resize(inv, image.size, interpolation=cv2.INTER_NEAREST), cv2.resize(valid, image.size,
                                                                                         interpolation=cv2.INTER_NEAREST)>0


def score(prediction, inverse, valid, seed):
    x, truth = prediction[valid], inverse[valid]
    index = np.random.default_rng(seed).permutation(len(x))
    split = len(index)//5
    train, test = index[:split], index[split:]
    a, b = np.linalg.lstsq(np.stack([x[train], np.ones(split)], axis=1), truth[train], rcond=None)[0]
    measured = 1/truth[test]
    aligned = 1/np.maximum(a*x[test]+b, 1e-3)
    ratio = np.maximum(aligned/measured, measured/aligned)
    return {"valid_pixels": int(valid.sum()), "alignment_pixels": int(split), "scored_pixels": int(len(test)),
            "inverse_depth_scale": float(a), "inverse_depth_shift": float(b),
            "absrel": float(np.mean(np.abs(aligned-measured)/measured)),
            "rmse_m": float(np.sqrt(np.mean((aligned-measured)**2))), "delta_1_25": float(np.mean(ratio<1.25))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("var/step4/middlebury"))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--moge", action="store_true", help="Also evaluate installed MoGe-2 weights and dependencies.")
    args = parser.parse_args()
    prepare(args.root)
    if args.prepare_only:
        return
    data = {scene: source(args.root/scene) for scene in SCENES}
    cfg = Settings.from_env().model_copy(update={"device": "cuda", "scheduler_policy": "lru"})
    models = Models(cfg)
    evidence = {"schema": 1, "name": "Middlebury 2014 local depth subset", "hardware": hardware(),
                "source": ROOT, "seed": 82661, "profiles": {}}
    for profile, size in DEPTH_SIZE.items():
        rows = []
        for scene, (image, inverse, valid) in data.items():
            def forward(model, processor, device):
                batch = processor(images=image, size={"height": size, "width": size}, return_tensors="pt").to(device)
                return processor.post_process_depth_estimation(model(**batch), target_sizes=[(image.height, image.width)]
                                                               )[0]["predicted_depth"].cpu().float().numpy()
            start = perf_counter()
            with inference_profile(profile):
                prediction, metrics = models.extra.run("depth-anything", forward)
            row = {"scene": scene, "size": list(image.size), "latency_ms": round(1000*(perf_counter()-start), 2),
                   "model": metrics, **score(prediction, inverse, valid, 82661)}
            rows.append(row)
            print(profile, scene, row["absrel"], flush=True)
        evidence["profiles"][profile] = rows
    if args.moge:
        from torchvision.transforms.functional import to_tensor

        models.extra.unload()
        evidence["moge2"] = {}
        for profile, tokens in (("fast", 768), ("balanced", 1200), ("precise", 1600)):
            rows = []
            for scene, (image, inverse, valid) in data.items():
                image = image.copy()
                image.thumbnail((1080, 1080))

                def forward_geometry(model, _, device):
                    output = model.infer(to_tensor(image).to(device), num_tokens=tokens, use_fp16=False)
                    return output["depth"].cpu().float().numpy(), output["mask"].cpu().numpy()

                start = perf_counter()
                with inference_profile(profile):
                    (depth, mask), metrics = models.extra.run("moge2", forward_geometry)
                elapsed = 1000*(perf_counter()-start)
                # Align at the same label-grid dimensions as the Depth Anything evaluation.
                shape = (inverse.shape[1], inverse.shape[0])
                depth = cv2.resize(depth, shape, interpolation=cv2.INTER_NEAREST)
                mask = cv2.resize(mask.astype("uint8"), shape, interpolation=cv2.INTER_NEAREST)>0
                common = valid & mask & np.isfinite(depth) & (depth > 0)
                if common.sum() < 10:
                    raise ValueError(f"Insufficient valid MoGe overlap on {scene}.")
                predicted = np.divide(1, depth, out=np.zeros_like(depth), where=common)
                truth = 1/inverse[common]
                rows.append({"scene": scene, "geometry_tokens": tokens, "latency_ms": round(elapsed, 2),
                             "model": metrics, "label_coverage": float(common.sum()/valid.sum()),
                             "learned_scale_absrel": float(np.mean(np.abs(depth[common]-truth)/truth)),
                             **score(predicted, inverse, common, 82661)})
                print("moge2", profile, scene, rows[-1]["absrel"], flush=True)
            evidence["moge2"][profile] = rows
    (args.root/"results.json").write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8")
    models.extra.unload()


if __name__ == "__main__":
    main()
