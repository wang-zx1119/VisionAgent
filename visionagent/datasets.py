import json
import random
import zipfile
from collections import Counter
from io import BytesIO
from typing import Literal

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field, model_validator

from .contracts import Arguments, ToolResult
from .tools import Tool
from .vision2d import QueryArgs, SegmentArgs, detection, read_json, save_json, segment, source, uncompressed_rle


class Annotation(BaseModel):
    label: str = Field(min_length=1,max_length=100)
    box: tuple[float,float,float,float]
    mask_artifact_id: str | None = None


class Sample(BaseModel):
    artifact_id: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    status: Literal["pending","auto","reviewed"] = "pending"
    annotations: list[Annotation] = Field(default_factory=list,max_length=100)

    @model_validator(mode="after")
    def bounds(self):
        for row in self.annotations:
            x1,y1,x2,y2 = row.box
            if not (0<=x1<x2<=self.width and 0<=y1<y2<=self.height):
                raise ValueError("Annotation box is outside the image.")
        return self


class Dataset(BaseModel):
    title: str = Field(min_length=1,max_length=100)
    parent_id: str | None = None
    classes: list[str] = Field(min_length=1,max_length=80)
    samples: list[Sample] = Field(min_length=1,max_length=12)

    @model_validator(mode="after")
    def check_categories(self):
        if len(set(self.classes))!=len(self.classes) or any(not name.strip() or len(name)>100 for name in self.classes):
            raise ValueError("Dataset categories must be distinct and nonempty.")
        if len({row.artifact_id for row in self.samples})!=len(self.samples):
            raise ValueError("Duplicate source image.")
        if any(row.label not in self.classes for sample in self.samples for row in sample.annotations):
            raise ValueError("An annotation uses an unknown category.")
        return self


class CreateArgs(Arguments):
    image_ids: list[str] = Field(default_factory=list,max_length=11)
    classes: list[str] = Field(min_length=1,max_length=80)
    title: str = Field(default="Dataset",min_length=1,max_length=100)


class AutoArgs(Arguments):
    model_queries: list[str] = Field(default_factory=list,max_length=12)
    segmentation: bool = True
    threshold: float = Field(default=0.25,ge=0.05,le=0.95)


class ExportArgs(Arguments):
    format: Literal["coco-detection","coco-segmentation","yolo-detection","yolo-segmentation"] = "coco-detection"
    split: tuple[float,float,float] = (0.8,0.2,0)
    reviewed_only: bool = False
    seed: int = 7


def dataset_summary(dataset):
    labels = Counter(row.label for sample in dataset.samples for row in sample.annotations)
    return {"title":dataset.title,"samples":len(dataset.samples),"classes":dataset.classes,"counts":dict(labels),
            "statuses":dict(Counter(sample.status for sample in dataset.samples))}


def save_dataset(ctx,dataset):
    asset = save_json(ctx,"dataset.json",dataset.model_dump(mode="json"),"dataset_data")
    return ToolResult(kind="dataset",data={**dataset_summary(dataset),"dataset_id":asset["id"]},
                      artifacts=[asset])


def create(ctx,args):
    ids = list(dict.fromkeys([args.artifact_id,*args.image_ids]))
    samples = []
    for ident in ids:
        image = source(ctx,ident)
        samples.append(Sample(artifact_id=ident,width=image.width,height=image.height))
    return save_dataset(ctx,Dataset(title=args.title,classes=args.classes,samples=samples))


def authorize_manifest(ctx,dataset):
    # All references are already session-scoped when the manifest is created or edited.
    refs = {sample.artifact_id for sample in dataset.samples}
    refs.update(row.mask_artifact_id for sample in dataset.samples for row in sample.annotations if row.mask_artifact_id)
    for ident in refs:
        if ctx.store.artifact(ctx.session_id,ident) is None:
            raise ValueError("Dataset references a missing session artifact.")
    ctx.available.update(refs)


def automatic(ctx,args,bank):
    dataset = Dataset.model_validate(read_json(ctx,args.artifact_id,"dataset_data"))
    authorize_manifest(ctx,dataset)
    dataset.parent_id = args.artifact_id
    outputs = []
    targets = [sample for sample in dataset.samples if sample.status!="reviewed"]
    for index,sample in enumerate(targets):
        params = QueryArgs(artifact_id=sample.artifact_id,queries=dataset.classes,model_queries=args.model_queries,
                           threshold=args.threshold)
        result = detection(ctx,params,bank,"grounding-dino")
        labels = result.data["detections"]
        ctx.available.update(item["id"] for item in result.artifacts)
        outputs.extend(result.artifacts)
        if args.segmentation and labels:
            result = segment(ctx,SegmentArgs(artifact_id=sample.artifact_id,detections_id=result.artifacts[1]["id"]),bank)
            labels = [row for row in result.data["instances"] if row["box"] and row["label"] in dataset.classes]
            ctx.available.update(item["id"] for item in result.artifacts)
            outputs.extend(result.artifacts)
        sample.annotations = [Annotation(label=row["label"],box=row["box"],mask_artifact_id=row.get("mask_artifact_id"))
                              for row in labels if row["label"] in dataset.classes]
        sample.status = "auto"
        ctx.emit("progress",{"name":"auto_label_dataset","stage":"Batch labels","done":index+1,"total":len(targets)})
    saved = save_dataset(ctx,dataset)
    saved.artifacts.extend(outputs)
    return saved


def mask_for(ctx,annotation,sample):
    if not annotation.mask_artifact_id:
        raise ValueError("Segmentation export requires masks for every exported annotation.")
    with Image.open(ctx.get(annotation.mask_artifact_id,"mask")[1]) as image:
        mask = np.asarray(image.convert("L"))>0
    if mask.shape!=(sample.height,sample.width) or not mask.any():
        raise ValueError("Mask is empty or does not align with the image.")
    return mask


def polygon(mask):
    contours,_ = cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Mask is empty.")
    points = max(contours,key=cv2.contourArea).reshape(-1,2)
    if len(points)<3:
        raise ValueError("Mask cannot be represented as a YOLO polygon.")
    return points


def splits_for(samples,fractions,seed):
    if any(not 0<=value<=1 for value in fractions) or abs(sum(fractions)-1)>1e-6 or fractions[0]<=0:
        raise ValueError("Train/validation/test fractions must sum to one and train must be nonzero.")
    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)
    count = len(shuffled)
    train = max(1,min(count,round(count*fractions[0])))
    val = min(count-train,round(count*fractions[1]))
    if fractions[1]>0 and train==count and count>=2:
        train -= 1
        val = 1
    if fractions[2]==0:
        val = count-train
    return {"train":shuffled[:train],"val":shuffled[train:train+val],"test":shuffled[train+val:]}


def export(ctx,args):
    dataset = Dataset.model_validate(read_json(ctx,args.artifact_id,"dataset_data"))
    authorize_manifest(ctx,dataset)
    selected = [row for row in dataset.samples if not args.reviewed_only or row.status=="reviewed"]
    if not selected:
        raise ValueError("No images match the review filter.")
    groups = splits_for(selected,args.split,args.seed)
    class_index = {label:i for i,label in enumerate(dataset.classes)}
    coco = args.format.startswith("coco")
    masks = args.format.endswith("segmentation")
    output = BytesIO()
    count = annotation_id = image_id = 0
    with zipfile.ZipFile(output,"w",compression=zipfile.ZIP_DEFLATED) as archive:
        for name,samples in groups.items():
            images,annotations = [],[]
            for sample in samples:
                image_id += 1
                img_name = f"{sample.artifact_id}.jpg"
                photo = source(ctx,sample.artifact_id)
                stream = BytesIO()
                photo.save(stream,format="JPEG",quality=92)
                archive.writestr(f"images/{name}/{img_name}",stream.getvalue())
                images.append({"id":image_id,"width":sample.width,"height":sample.height,
                               "file_name":f"images/{name}/{img_name}","review_status":sample.status})
                lines = []
                for label in sample.annotations:
                    annotation_id += 1
                    category = class_index[label.label]
                    x1,y1,x2,y2 = label.box
                    w,h = x2-x1,y2-y1
                    if masks:
                        mask = mask_for(ctx,label,sample)
                    if coco:
                        record = {"id":annotation_id,"image_id":image_id,"category_id":category+1,
                                  "bbox":[x1,y1,w,h],"area":w*h,"iscrowd":0}
                        if masks:
                            ys,xs = np.where(mask)
                            record.update(segmentation=uncompressed_rle(mask),area=int(mask.sum()),
                                          bbox=[int(xs.min()),int(ys.min()),int(xs.max()-xs.min()+1),int(ys.max()-ys.min()+1)],
                                          iscrowd=0)
                        annotations.append(record)
                    else:
                        coords = [(x1+x2)/(2*sample.width),(y1+y2)/(2*sample.height),w/sample.width,h/sample.height]
                        if masks:
                            coords = (polygon(mask)/[sample.width,sample.height]).ravel().tolist()
                        if not all(0<=v<=1 for v in coords):
                            raise ValueError("Normalized training coordinates are outside [0, 1].")
                        lines.append(f"{category} " + " ".join(f"{v:.7f}" for v in coords))
                    count += 1
                if not coco:
                    archive.writestr(f"labels/{name}/{sample.artifact_id}.txt","\n".join(lines))
            if coco:
                archive.writestr(f"annotations/{name}.json",json.dumps({"images":images,"annotations":annotations,
                    "categories":[{"id":i+1,"name":label} for label,i in class_index.items()]},ensure_ascii=False))
        if not coco:
            listing = {"path":".","names":dataset.classes,**{name:f"images/{name}" for name,rows in groups.items() if rows}}
            archive.writestr("data.yaml",json.dumps(listing,ensure_ascii=False,indent=2))
        archive.writestr("review-status.json",json.dumps({row.artifact_id:row.status for row in selected}))
    with zipfile.ZipFile(output) as archive:
        if archive.testzip():
            raise ValueError("Archive integrity check failed.")
    data = {"format":args.format,"samples":len(selected),"annotations":count,
            "split":{name:len(rows) for name,rows in groups.items()},"reviewed_only":args.reviewed_only}
    archive = ctx.save(f"{args.format}.zip","application/zip","archive",output.getvalue())
    return ToolResult(kind="dataset",data=data,artifacts=[archive])


def tools(bank):
    return [
        Tool("create_dataset","Create a dataset","Use attached images and custom categories to create a reviewable dataset.",
             CreateArgs,("image",),create,("dataset_data",),timeout=60),
        Tool("auto_label_dataset","Batch auto-label dataset","Detect custom categories and optionally create SAM masks in batches.",
             AutoArgs,("dataset_data",),lambda c,a:automatic(c,a,bank),("dataset_data","mask"),
             "Grounding DINO / SAM 2.1","CPU / CUDA",540),
        Tool("export_dataset","Export training data","Export COCO or YOLO detection / segmentation with deterministic splits.",
             ExportArgs,("dataset_data",),export,("archive",),timeout=180),
    ]
