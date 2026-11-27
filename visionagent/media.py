import io
from contextlib import contextmanager
from pathlib import Path

import cv2
from PIL import Image, ImageOps

IMAGE_FORMATS = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}
VIDEO_SUFFIXES = {".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime", ".avi": "video/x-msvideo"}
MAX_PIXELS = 24_000_000


def apply_pixel_limit(width: int, height: int) -> None:
    if width <= 0 or height <= 0 or width * height > MAX_PIXELS:
        raise ValueError("Media dimensions exceed the 24 megapixel limit.")


def open_image(source: Path | io.BytesIO) -> Image.Image:
    with Image.open(source) as image:
        if image.format not in IMAGE_FORMATS:
            raise ValueError("Unsupported image format.")
        apply_pixel_limit(*image.size)
        if getattr(image, "is_animated", False):
            raise ValueError("Animated image uploads are unsupported.")
        result = ImageOps.exif_transpose(image).convert("RGB")
        result.format = image.format
        return result


@contextmanager
def open_video(path: Path):
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not capture.isOpened():
            raise ValueError("Video cannot be decoded.")
        yield capture
    finally:
        capture.release()


def video_info(capture) -> dict:
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    apply_pixel_limit(width, height)
    fps = capture.get(cv2.CAP_PROP_FPS)
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not 0 < fps <= 1000 or not 0 < frames <= 10_000_000:
        raise ValueError("Invalid video duration or frame rate.")
    return {"width": width, "height": height, "fps": fps, "frames": frames,
            "duration_seconds": frames / fps}


def video_matches(suffix: str, head: bytes) -> bool:
    if suffix in {".mp4", ".mov"}:
        return head[4:8] in {b"ftyp", b"moov", b"mdat", b"wide", b"free"}
    if suffix == ".webm":
        return head.startswith(bytes.fromhex("1a45dfa3")) and b"webm" in head
    if suffix == ".avi":
        return head[:4] == b"RIFF" and head[8:12] == b"AVI "
    return False


def validate_upload(path: Path, suffix: str) -> tuple[str, str]:
    allowed = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}
    if suffix in allowed:
        try:
            image = open_image(path)
            if allowed[suffix] != image.format:
                raise ValueError("File content does not match its extension.")
            return IMAGE_FORMATS[image.format], "image"
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError("Image cannot be decoded.") from exc
    with path.open("rb") as source:
        head = source.read(256)
    if not video_matches(suffix, head):
        raise ValueError("File type does not match a supported video container.")
    with open_video(path) as capture:
        video_info(capture)
        success, _ = capture.read()
        if not success:
            raise ValueError("Cannot decode the first video frame.")
    return VIDEO_SUFFIXES[suffix], "video"


def image_bytes(image: Image.Image, fmt: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()
