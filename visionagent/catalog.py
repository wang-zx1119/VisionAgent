import hashlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from typing import Callable

import httpx


@dataclass(frozen=True)
class ModelSpec:
    id: str
    title: str
    capability: str
    source: str
    revision: str
    sha256: str
    files: tuple[str, ...]
    license: str

    @property
    def hf(self) -> bool:
        return not self.source.startswith("https://")

    def url(self, file: str) -> str:
        return f"https://huggingface.co/{self.source}/resolve/{self.revision}/{file}" if self.hf else self.source


MODELS = {spec.id: spec for spec in (
    ModelSpec("grounding-dino", "Grounding DINO Tiny", "Open-vocabulary detection",
              "IDEA-Research/grounding-dino-tiny", "a2bb814dd30d776dcf7e30523b00659f4f141c71",
              "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3",
              ("model.safetensors", "config.json", "preprocessor_config.json", "tokenizer.json",
               "tokenizer_config.json", "vocab.txt"), "Apache-2.0"),
    ModelSpec("sam2", "SAM 2.1 Hiera Tiny", "Prompted instance segmentation",
              "facebook/sam2.1-hiera-tiny", "de431c4043854a71d8101e17995dfe596bf101a5",
              "48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7",
              ("model.safetensors", "config.json", "preprocessor_config.json", "processor_config.json"), "Apache-2.0"),
    ModelSpec("depth-anything", "Depth Anything V2 Small", "Relative inverse depth",
              "depth-anything/Depth-Anything-V2-Small-hf", "5426e4f0f36572d16453bbda7a8389317b1bef99",
              "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70",
              ("model.safetensors", "config.json", "preprocessor_config.json"), "Apache-2.0"),
    ModelSpec("rt-detr", "RT-DETRv2 R18", "COCO object detection",
              "PekingU/rtdetr_v2_r18vd", "5650961749fa93567c0d46fc7f43ea4f9e914107",
              "d18309d0d7ea57048138885c4c6ecfcb1e24506fc6153b94ad484f8ab62c7115",
              ("model.safetensors", "config.json", "preprocessor_config.json"), "Apache-2.0"),
    ModelSpec("moge2", "MoGe-2 ViT-B Normal", "Single-view point maps, estimated intrinsics and depth",
              "Ruicheng/moge-2-vitb-normal", "ca5f0e07ff01d3e5a364c1d954ed12ee1814b368",
              "16b8110e86d5dc5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6",
              ("model.pt",), "MIT"),
    ModelSpec("mobilenet", "MobileNet V3 Small", "ImageNet classification / patch features",
              "https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth", "IMAGENET1K_V1",
              "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f",
              ("mobilenet_v3_small-047dcff4.pth",), "See torchvision weight terms"),
    ModelSpec("keypoint-rcnn", "Keypoint R-CNN ResNet50 FPN", "COCO person keypoints",
              "https://download.pytorch.org/models/keypointrcnn_resnet50_fpn_coco-fc266e95.pth", "COCO_V1",
              "fc266e953d2b302cdcbb9ae66f71f6b0d4649928bf02dc573961e361e4918926",
              ("keypointrcnn_resnet50_fpn_coco-fc266e95.pth",), "See torchvision weight terms"),
)}


def installed(root: Path, spec: ModelSpec) -> bool:
    folder = root / spec.id
    return (folder / ".revision").is_file() and (folder / ".revision").read_text().strip() == spec.revision and all(
        (folder / filename).is_file() for filename in spec.files
    )


def download(root: Path, spec: ModelSpec, notify: Callable[[dict], None]) -> None:
    if installed(root, spec):
        return
    folder = root / spec.id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ".revision").unlink(missing_ok=True)
    with httpx.Client(timeout=httpx.Timeout(55, connect=15), follow_redirects=True) as client:
        for filename in spec.files:
            target = folder / filename
            weight = filename == spec.files[0]
            if weight and target.is_file():
                with target.open("rb") as existing:
                    if hashlib.file_digest(existing, "sha256").hexdigest().startswith(spec.sha256):
                        continue
            with NamedTemporaryFile(dir=folder, delete=False) as scratch:
                temporary = Path(scratch.name)
            try:
                for attempt in range(8):
                    count = temporary.stat().st_size
                    headers = {"Range": f"bytes={count}-"} if count else {}
                    try:
                        with client.stream("GET", spec.url(filename), headers=headers,
                                           params={"download": "true"} if spec.hf else None) as response:
                            response.raise_for_status()
                            append = count and response.status_code == 206
                            if not append:
                                count = 0
                            length = count + int(response.headers.get("Content-Length", 0))
                            with temporary.open("ab" if append else "wb") as stream:
                                for block in response.iter_bytes():
                                    stream.write(block)
                                    count += len(block)
                                    if count > (850_000_000 if weight else 5_000_000):
                                        raise ValueError("Model file exceeded its download limit.")
                                    notify({"file": filename, "bytes": count, "total_bytes": length})
                        break
                    except (httpx.TransportError, httpx.HTTPStatusError):
                        if attempt == 7:
                            raise
                        sleep(min(0.5 * 2**attempt, 4))
                if weight:
                    with temporary.open("rb") as stream:
                        if not hashlib.file_digest(stream, "sha256").hexdigest().startswith(spec.sha256):
                            raise ValueError("Model weight checksum mismatch.")
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
    marker = folder / ".revision.tmp"
    marker.write_text(spec.revision)
    marker.replace(folder / ".revision")
