from collections import Counter
from hashlib import sha256
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageDraw
from pydantic import Field

from .contracts import Arguments, DetectArgs, Detection, Detections, ToolResult
from .media import image_bytes, open_image
from .models import ModelError
from .profiling import measure
from .scheduler import PROFILE
from .tools import Tool, annotate


class QueryArgs(Arguments):
    queries: list[str] = Field(min_length=1, max_length=12)
    model_queries: list[str] = Field(default_factory=list, max_length=12,
        description="English translations of queries, same order. Required for unsupported non-English labels.")
    threshold: float = Field(default=0.25, ge=0.05, le=0.95)


class SegmentArgs(Arguments):
    boxes: list[tuple[float, float, float, float]] = Field(default_factory=list, max_length=12)
    points: list[tuple[float, float]] = Field(default_factory=list, max_length=16)
    labels: list[int] = Field(default_factory=list, max_length=16)
    detections_id: str | None = None


class CropArgs(Arguments):
    box: tuple[int, int, int, int] | None = None


class CompareArgs(Arguments):
    reference_id: str


TRANSLATIONS = {"人": "person", "行人": "person", "人物": "person", "汽车": "car",
                "红色汽车": "red car", "猫": "cat", "狗": "dog", "椅子": "chair",
                "沙发": "sofa", "桌子": "table", "电子元件": "electronic components", "工业零件": "industrial parts"}


def source(ctx, ident):
    return open_image(ctx.get(ident, "image", "annotation")[1])


def save_image(ctx, image, name, kind="image"):
    return ctx.save(name, "image/png", kind, image_bytes(image))


def save_json(ctx, name, data, kind="structured"):
    import json
    return ctx.save(name, "application/json", kind, json.dumps(data, ensure_ascii=False, allow_nan=False).encode())


def read_json(ctx, ident, *kinds):
    import json
    path = ctx.get(ident, *kinds)[1]
    if path.stat().st_size > 16 * 1024**2:
        raise ValueError("Structured input exceeds 16 MiB.")
    return json.loads(path.read_bytes())


def detect_candidates(bank, image, args, name):
    import torch
    from torchvision.ops import batched_nms

    grounding = name == "grounding-dino"
    originals = [query.strip() for query in args.queries] if grounding else []
    prompts = []
    if grounding:
        prompts = args.model_queries or [TRANSLATIONS.get(label, label) for label in originals]
        prompts = [label.strip().rstrip(".").lower() for label in prompts]
        if (len(prompts) != len(originals) or len(set(prompts)) != len(prompts)
                or any(not label or len(label) > 100 or not label.isascii() for label in prompts)):
            raise ValueError("Supply one distinct English model query for each original label.")

    def forward(model, processor, device):
        with measure("preprocess_ms"):
            if grounding:
                edge, limit = {"fast": (480, 800), "balanced": (640, 960), "precise": (800, 1280)}[PROFILE.get()]
                batch = processor(images=image, text=[prompts], size={"shortest_edge": edge, "longest_edge": limit},
                                  return_tensors="pt")
            else:
                batch = processor(images=image, return_tensors="pt")
        with measure("input_transfer_ms"):
            batch = batch.to(device)
        with measure("forward_dispatch_ms"):
            prediction = model(**batch)
        target = [(image.height, image.width)]
        with measure("postprocess_ms"):
            if grounding:
                result = processor.post_process_grounded_object_detection(
                    prediction, batch.input_ids, threshold=args.threshold, text_threshold=0.22, target_sizes=target)[0]
                labels = result["text_labels"]
            else:
                result = processor.post_process_object_detection(
                    prediction, threshold=args.threshold, target_sizes=target)[0]
                labels = [model.config.id2label[index] for index in result["labels"].tolist()]
            vocab = {label: index for index, label in enumerate(dict.fromkeys(labels))}
            label_ids = torch.tensor([vocab[label] for label in labels], device=result["boxes"].device, dtype=torch.long)
            selected = batched_nms(result["boxes"], result["scores"], label_ids, 0.55)[:100]
        with measure("output_transfer_ms"):
            indices = selected.tolist()
            boxes = result["boxes"][selected].tolist()
            scores = result["scores"][selected].tolist()
        return list(zip(boxes, scores, [labels[index] for index in indices]))

    candidates, metrics = bank.run(name, forward)
    rows = []
    for box, confidence, label in candidates:
        label = label.strip()
        if not label:
            continue
        translated = next((original for original, prompt in zip(originals, prompts) if prompt == label), label)
        if not grounding and args.labels and label not in args.labels:
            continue
        x1, y1, x2, y2 = box
        box = (max(0, x1), max(0, y1), min(image.width, x2), min(image.height, y2))
        if box[2] > box[0] and box[3] > box[1]:
            rows.append(Detection(instance_id=len(rows)+1, label=translated, confidence=confidence, box=box))
        if len(rows) == getattr(args, "max_detections", 100):
            break
    output = Detections(width=image.width, height=image.height, detections=rows, **metrics)
    return output, {**metrics, "queries": originals, "model_queries": prompts}


def detection(ctx, args, bank, name):
    image = source(ctx, args.artifact_id)
    output, info = detect_candidates(bank, image, args, name)
    data = {**info, **output.model_dump(mode="json"), "source_artifact_id": args.artifact_id,
            "total": len(output.detections), "counts": dict(Counter(item.label for item in output.detections))}
    return ToolResult(kind="detections", data=data, artifacts=[
        save_image(ctx, annotate(image, output), f"{name}-boxes.png", "annotation"),
        save_json(ctx, f"{name}-detections.json", data, "detections_data"),
    ])


def uncompressed_rle(mask):
    flat = np.asarray(mask, dtype=np.uint8).ravel(order="F")
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.concatenate(([0], changes, [flat.size]))).tolist()
    if flat[0]:
        counts.insert(0, 0)
    return {"size": list(mask.shape), "counts": counts}


def segment(ctx, args, bank):
    image = source(ctx, args.artifact_id)
    rows = []
    if args.detections_id:
        previous = read_json(ctx, args.detections_id, "detections_data")
        if previous["source_artifact_id"] != args.artifact_id:
            raise ValueError("Detection coordinates refer to a different image.")
        rows = previous["detections"][:12]
    boxes = args.boxes or [row["box"] for row in rows]
    if bool(boxes) == bool(args.points) or (args.boxes and args.detections_id):
        raise ValueError("Choose detection boxes, explicit boxes, or point prompts.")
    if any(not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height) for x1,y1,x2,y2 in boxes):
        raise ValueError("Segmentation box is outside the image.")
    if any(not (0 <= x < image.width and 0 <= y < image.height) for x,y in args.points):
        raise ValueError("Segmentation point is outside the image.")
    labels = args.labels or [1] * len(args.points)
    if len(labels) != len(args.points) or any(label not in (0,1) for label in labels):
        raise ValueError("Point labels must match points and be zero or one.")

    def forward(model, processor, device):
        prompts = {"input_boxes": [[list(box) for box in boxes]]} if boxes else {
            "input_points": [[[list(point) for point in args.points]]], "input_labels": [[labels]]}
        batch = processor(images=image, return_tensors="pt", **prompts)
        sizes = batch.pop("original_sizes")
        import torch

        pixels = batch.pop("pixel_values").to(device)
        signature = (ctx.session_id, image.size, sha256(image.tobytes()).digest(), device,
                     torch.is_autocast_enabled("cuda"))
        features, hit = bank.sam_image_features(signature, lambda: model.get_image_embeddings(pixels))
        prediction = model(**batch.to(device), image_embeddings=features, multimask_output=False)
        masks = processor.post_process_masks(prediction.pred_masks.cpu(), sizes.cpu())[0]
        return masks[:, 0].numpy() > 0, prediction.iou_scores[0, :, 0].cpu().tolist(), hit

    (masks, scores, hit), metrics = bank.run("sam2", forward)
    metrics["sam_image_cache_hit"] = hit
    canvas = np.asarray(image).copy()
    artifacts, instances = [], []
    for index, (mask, score) in enumerate(zip(masks, scores)):
        name = rows[index]["label"] if rows else "object"
        mask_artifact = save_image(ctx, Image.fromarray(mask.astype(np.uint8)*255), f"mask-{index+1}.png", "mask")
        color = np.array([(106,114,227), (235,145,68), (87,173,139)][index % 3])
        canvas[mask] = (0.55 * canvas[mask] + 0.45 * color).astype(np.uint8)
        y, x = np.where(mask)
        box = [int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1] if len(x) else None
        instances.append({"instance_id": index+1, "label": name, "box": box, "area_pixels": int(mask.sum()),
                          "score": score, "mask_artifact_id": mask_artifact["id"]})
        artifacts.append(mask_artifact)
    data = {**metrics, "width": image.width, "height": image.height, "coordinates": "xyxy_pixels_top_left",
            "source_artifact_id": args.artifact_id, "instances": instances, "total": len(instances),
            "counts": dict(Counter(row["label"] for row in instances))}
    return ToolResult(kind="mask", data=data, artifacts=[
        save_image(ctx, Image.fromarray(canvas), "segmentation.png", "annotation"),
        save_json(ctx, "instances.json", {**data, "instances": [
            {**row, "segmentation": uncompressed_rle(mask)} for row, mask in zip(instances, masks)
        ]}, "instances_data"), *artifacts,
    ])


def classify(ctx, args, bank):
    from torchvision.models import MobileNet_V3_Small_Weights

    image = source(ctx, args.artifact_id)
    if args.box:
        x1,y1,x2,y2 = args.box
        if not 0 <= x1 < x2 <= image.width or not 0 <= y1 < y2 <= image.height:
            raise ValueError("Classification crop is outside the image.")
        image = image.crop(args.box)

    def forward(model, processor, device):
        scores, labels = model(processor(image).unsqueeze(0).to(device)).softmax(-1)[0].topk(5)
        names = MobileNet_V3_Small_Weights.DEFAULT.meta["categories"]
        return [{"label": names[label], "confidence": score} for label, score in zip(labels.tolist(), scores.tolist())]

    rows, metrics = bank.run("mobilenet", forward, onnx_shape=(224, 224))
    data = {**metrics, "predictions": rows, "source_artifact_id": args.artifact_id, "box": args.box}
    return ToolResult(kind="table", data=data, artifacts=[save_json(ctx, "classification.json", data)])


def pose(ctx, args, bank):
    from torchvision.transforms.functional import to_tensor

    image = source(ctx, args.artifact_id)

    def forward(model, _, device):
        output = model([to_tensor(image).to(device)])[0]
        return [{"score": s, "box": b, "keypoints": k, "keypoint_scores": ks}
            for s,b,k,ks in zip(*(output[key].cpu().tolist() for key in ("scores","boxes","keypoints","keypoints_scores")))
            if s >= 0.65][:10]

    rows, metrics = bank.run("keypoint-rcnn", forward)
    draw = ImageDraw.Draw(image)
    edges = ((0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),
             (11,12),(11,13),(13,15),(12,14),(14,16))
    for row in rows:
        points = row["keypoints"]
        for left,right in edges:
            if min(row["keypoint_scores"][left],row["keypoint_scores"][right]) > 0:
                draw.line([tuple(points[left][:2]),tuple(points[right][:2])], fill="#83d9c4", width=3)
        for (x,y,_), score in zip(points,row["keypoint_scores"]):
            if score > 0:
                draw.ellipse((x-3,y-3,x+3,y+3), fill="#ffb762")
    data = {**metrics, "people": rows, "width": image.width, "height": image.height,
            "source_artifact_id": args.artifact_id}
    return ToolResult(kind="image", data=data, artifacts=[
        save_image(ctx, image, "pose.png", "annotation"), save_json(ctx, "keypoints.json", data)])


def ocr(ctx, args):
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as error:
        raise ModelError("Install the ocr profile to use RapidOCR.") from error
    image = source(ctx, args.artifact_id)
    rows, timing = RapidOCR()(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
    draw = ImageDraw.Draw(image)
    regions = []
    for points, text, confidence in rows or []:
        xy = [tuple(map(float, point)) for point in points]
        draw.line([*xy, xy[0]], fill="#ec9653", width=3)
        regions.append({"box": xy, "text": text, "confidence": float(confidence)})
    data = {"model": "RapidOCR PP-OCR", "version": "1.4.4", "device": "cpu", "regions": regions,
            "width": image.width, "height": image.height, "source_artifact_id": args.artifact_id,
            "timing_seconds": [float(x) for x in timing or []]}
    return ToolResult(kind="image", data=data, artifacts=[
        save_image(ctx, image, "ocr-regions.png", "annotation"), save_json(ctx, "ocr.json", data)])


def compare(ctx, args):
    image, ref = (source(ctx, ident) for ident in (args.artifact_id,args.reference_id))
    if image.size != ref.size:
        raise ValueError("Image comparison requires the same dimensions.")
    delta = cv2.absdiff(np.asarray(image), np.asarray(ref))
    heat = cv2.cvtColor(cv2.applyColorMap(delta.max(axis=2),cv2.COLORMAP_MAGMA),cv2.COLOR_BGR2RGB)
    return ToolResult(kind="image", data={"mean_absolute_difference": float(delta.mean()),
                      "fraction_changed": float(np.mean(delta.max(axis=2)>0)), "source_artifact_id": args.artifact_id},
                      artifacts=[save_image(ctx,Image.fromarray(heat),"difference.png","annotation")])


def tools(bank):
    return [
        Tool("detect_rt_detr", "RT-DETR detection", "Detect and count COCO classes with RT-DETRv2.", DetectArgs, ("image",),
             lambda c,a: detection(c,a,bank,"rt-detr"), ("annotation","detections_data"), "rt-detr", "CPU / CUDA", 120),
        Tool("detect_open_vocab", "Open-vocabulary detection", "Find user-specified objects. Supply queries and English model_queries for translated terms.",
             QueryArgs, ("image",), lambda c,a: detection(c,a,bank,"grounding-dino"),
             ("annotation","detections_data"), "grounding-dino", "CPU / CUDA", 150),
        Tool("segment_instances", "Segment instances", "Use boxes, compatible detection JSON, or points to create object masks.",
             SegmentArgs, ("image",), lambda c,a: segment(c,a,bank),
             ("annotation","instances_data","mask"), "sam2", "CPU / CUDA", 180),
        Tool("classify_image", "Classify image", "Classify the full image or a crop using ImageNet.", CropArgs, ("image",),
             lambda c,a: classify(c,a,bank), ("structured",), "mobilenet", "CPU / CUDA", 90),
        Tool("detect_pose", "Detect human pose", "Find COCO human body keypoints and draw skeletons.", Arguments, ("image",),
             lambda c,a: pose(c,a,bank), ("annotation","structured"), "keypoint-rcnn", "CPU / CUDA", 120),
        Tool("read_text", "Read image text", "Locate and transcribe Chinese and English text.", Arguments, ("image",),
             ocr, ("annotation","structured"), "RapidOCR", "CPU", 90),
        Tool("compare_images", "Compare aligned images", "Render pixel differences between same-sized aligned images.",
             CompareArgs, ("image",), compare, ("annotation",)),
    ]
