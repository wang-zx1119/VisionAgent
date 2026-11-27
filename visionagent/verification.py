"""Bounded, reproducible checks over outputs from the existing visual adapters."""
import json
import math
from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image

from .contracts import Detections, ToolResult
from .plans import IDENTIFIER


@dataclass
class Finding:
    code: str
    detail: str
    severity: str = "warning"


class VerificationError(ValueError):
    def __init__(self, findings, output):
        self.findings = findings
        self.output = output
        super().__init__("; ".join(item["detail"] for item in findings if item["severity"] == "error"))


def overlap(left, right):
    x1, y1, x2, y2 = left
    a1, b1, a2, b2 = right
    common = max(0, min(x2, a2)-max(x1, a1))*max(0, min(y2, b2)-max(y1, b1))
    return common / max((x2-x1)*(y2-y1)+(a2-a1)*(b2-b1)-common, 1e-9)


def verify(store, session, result, *, detailed=True):
    checked = ToolResult.model_validate(result)
    findings = []
    data = checked.data
    assets = {}

    def issue(code, detail, fatal=False):
        findings.append(Finding(code, detail, "error" if fatal else "warning"))

    try:
        json.dumps(data, allow_nan=False)
    except (ValueError, TypeError):
        issue("nonfinite", "Structured output contains invalid or nonfinite values.", True)
    for item in checked.artifacts:
        ident = item.get("id", "")
        stored = store.artifact(session, ident) if IDENTIFIER.fullmatch(ident) else None
        if stored is None or stored["kind"] != item.get("kind"):
            issue("artifact_scope", "Output artifact is missing or its declared kind differs.", True)
            continue
        path = store.blobs / ident
        if not path.is_file() or path.is_symlink() or path.stat().st_size != stored["size"]:
            issue("artifact_read", f"Unable to read {stored['name']}.", True)
            continue
        assets[ident] = (stored, path)
        if stored["mime"].startswith("image/"):
            try:
                with Image.open(path) as image:
                    image.verify()
            except (OSError, ValueError):
                issue("image_format", f"{stored['name']} is not a readable image.", True)
        elif stored["kind"] == "point_cloud":
            with path.open("rb") as stream:
                header = stream.read(8192)
            if not header.startswith(b"ply") or b"element vertex " not in header or b"end_header" not in header:
                issue("ply_format", f"{stored['name']} does not have a valid PLY header.", True)

    try:
        if checked.kind == "detections":
            detected = Detections.model_validate(data)
            if data.get("total", len(detected.detections)) != len(detected.detections):
                issue("detection_count", "Detection totals differ from the number of boxes.", True)
            if detailed:
                for index, item in enumerate(detected.detections):
                    duplicates = detected.detections[index+1:]
                    if any(other.label == item.label and overlap(item.box, other.box) > 0.82 for other in duplicates):
                        issue("duplicates", "Detection contains strongly overlapping instances of the same class.")
                        break
        if checked.kind == "mask":
            seen = set()
            instances = data["instances"]
            for row in instances:
                ident = row["mask_artifact_id"]
                if row["instance_id"] in seen or ident not in assets or assets[ident][0]["kind"] != "mask":
                    issue("mask_reference", "Mask instance IDs or output references are invalid.", True)
                    continue
                seen.add(row["instance_id"])
                with Image.open(assets[ident][1]) as image:
                    if image.size != (data["width"], data["height"]):
                        issue("mask_shape", "Mask dimensions differ from the source image.", True)
                    elif detailed:
                        area = int(np.count_nonzero(np.asarray(image.convert("L"))))
                        if area != row["area_pixels"]:
                            issue("mask_area", "Mask area differs from the reported area.", True)
                        elif not area:
                            issue("empty_mask", "The model returned an empty mask for this prompt.")
                        if row.get("box") is not None and image.getbbox() != tuple(row["box"]):
                            issue("mask_box", "Mask bounds do not match the reported instance box.", True)
        if checked.kind == "depth" and detailed:
            from .spatial import DEPTH_KIND, load_depth

            raw = assets[data["depth_id"]][1]
            values, source = load_depth(raw)
            if values.shape != (data["height"], data["width"]) or source != data["source_artifact_id"]:
                issue("depth_alignment", "Depth samples do not align with the source artifact.", True)
            if not np.isfinite(values).all() or data["scale"] != DEPTH_KIND:
                issue("depth_scale", "Depth scale or finite pixel validation failed.", True)
            elif float(np.ptp(values)) < 1e-6:
                issue("flat_depth", "The entire depth field is almost constant.")
        if checked.kind == "point_cloud" and detailed:
            if int(data.get("point_count", 0)) <= 0:
                issue("cloud_count", "Point cloud is empty.", True)
            for row in data.get("objects", []):
                if not np.all(np.asarray(row["min"]) <= np.asarray(row["max"])):
                    issue("cloud_box", "An object bounding volume is invalid.", True)
            for relation in data.get("layout", []):
                if "center_distance" in relation and (not math.isfinite(relation["center_distance"]) or relation["center_distance"] < 0):
                    issue("cloud_distance", "A reported center distance is invalid.", True)
            if data.get("geometry") == "sparse_sfm":
                ratio = data["registered_images"] / max(data["supplied_images"], 1)
                if ratio < 0.5:
                    issue("sfm_registration", f"Only {ratio:.0%} of submitted views registered.")
                if not math.isfinite(data["reprojection_error_pixels"]) or data["reprojection_error_pixels"] > 4:
                    issue("sfm_error", "Reprojection error is high or invalid.")
                for camera in data.get("cameras", []):
                    matrix = np.asarray(camera["world_to_camera"])
                    if matrix.shape != (3, 4) or not np.isfinite(matrix).all():
                        issue("sfm_pose", "A world-to-camera pose is invalid.", True)
        if checked.kind == "video" and detailed and data.get("track_artifact_id"):
            path = assets[data["track_artifact_id"]][1]
            tracks = json.loads(path.read_bytes())
            identifiers = {row["track_id"] for row in tracks["trajectories"]}
            events = [event for event in tracks["events"] if event["type"] == "cross"]
            if len({event["track_id"] for event in events}) != len(events) or len(events) != tracks["crossings"]:
                issue("crossing_count", "Crossing records contain duplicates or inconsistent totals.", True)
            if any(event["track_id"] not in identifiers or event["seconds"] < 0 for event in events):
                issue("tracking_event", "A crossing refers to an unknown track or invalid time.", True)
            for row in tracks["trajectories"]:
                times = [item["seconds"] for item in row["observations"]]
                if not times or any(second <= first for first, second in zip(times, times[1:])):
                    issue("tracking_time", "Track observation times do not increase.", True)
        if checked.kind == "inspection" and detailed:
            if not 0 < data["threshold"] <= 2:
                issue("inspection_threshold", "The inspection threshold is outside the feature score range.", True)
            for sample in data.get("samples", []):
                heat_map = assets[sample["heatmap_id"]][1]
                with Image.open(heat_map) as image:
                    if image.size != (sample["width"], sample["height"]):
                        issue("inspection_alignment", "Heat map dimensions differ from the sample.", True)
    except (KeyError, TypeError, ValueError, OSError) as error:
        issue("invalid_output", f"Unable to verify {checked.kind}: {type(error).__name__}.", True)
    payload = [asdict(item) for item in findings]
    if any(item["severity"] == "error" for item in payload):
        raise VerificationError(payload, result)
    return {"level": "vision" if detailed else "schema", "findings": payload}
