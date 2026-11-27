import csv
from io import BytesIO, StringIO

import cv2
import numpy as np
from PIL import Image
from pydantic import Field

from .contracts import Arguments, ToolResult
from .tools import Tool
from .vision2d import save_image, save_json, source


class TrainArgs(Arguments):
    reference_ids: list[str] = Field(min_length=1,max_length=7)
    project: str = Field(default="Inspection",min_length=1,max_length=80)


class InspectArgs(Arguments):
    model_id: str
    sample_ids: list[str] = Field(default_factory=list,max_length=7)
    threshold: float | None = Field(default=None,gt=0,le=2)


def features(bank, images):
    import torch
    from torchvision.transforms.functional import normalize, to_tensor

    def forward(model,processor,device):
        batch = torch.stack([normalize(to_tensor(image.resize((224,224))),
                                       [0.485,0.456,0.406],[0.229,0.224,0.225]) for image in images]).to(device)
        # Pretrained low/mid-level convolution features with local patch pooling.
        fmap = model.features[:7](batch)
        fmap = torch.nn.functional.avg_pool2d(fmap,3,stride=1,padding=1,count_include_pad=False)
        n,c,h,w = fmap.shape
        vectors = torch.nn.functional.normalize(fmap.permute(0,2,3,1).reshape(n,h*w,c),dim=-1)
        return vectors.cpu().numpy(),(h,w)

    return bank.run("mobilenet",forward)


def nearest(vectors, reference):
    return cv2.batchDistance(np.ascontiguousarray(vectors,np.float32),np.ascontiguousarray(reference,np.float32),
                             cv2.CV_32F,normType=cv2.NORM_L2,K=1)[0][:,0]


def fit(ctx,args,bank):
    ids = list(dict.fromkeys([args.artifact_id,*args.reference_ids]))
    if len(ids)<2:
        raise ValueError("Provide at least two distinct normal reference images.")
    (vectors,shape),metrics = features(bank,[source(ctx,item) for item in ids])
    leave_one_out = np.concatenate([
        nearest(row,np.delete(vectors,index,axis=0).reshape(-1,vectors.shape[-1]))
        for index,row in enumerate(vectors)
    ])
    threshold = max(0.05,float(np.quantile(leave_one_out,0.995)*1.15))
    output = BytesIO()
    memory = vectors.reshape(-1,vectors.shape[-1])
    np.savez_compressed(output,memory=memory,threshold=np.array(threshold),project=np.array(args.project),
                        reference_ids=np.asarray(ids))
    model = ctx.save("normal-patch-bank.npz","application/octet-stream","inspection_model",output.getvalue())
    data = {**metrics,"project":args.project,"algorithm":"MobileNetV3 patch embeddings + nearest normal neighbor",
            "reference_ids":ids,"patch_grid":shape,"memory_patches":len(memory),"threshold":threshold,"model_id":model["id"]}
    return ToolResult(kind="inspection",data=data,artifacts=[model,save_json(ctx,"inspection-training.json",data)])


def inspect(ctx,args,bank):
    path = ctx.get(args.model_id,"inspection_model")[1]
    with np.load(path,allow_pickle=False) as arrays:
        memory,threshold,project = arrays["memory"],float(arrays["threshold"]),str(arrays["project"])
        reference_ids = arrays["reference_ids"].tolist() if "reference_ids" in arrays else []
    threshold = args.threshold or threshold
    ids = list(dict.fromkeys([args.artifact_id,*args.sample_ids]))
    images = [source(ctx,item) for item in ids]
    (vectors,shape),metrics = features(bank,images)
    artifacts,result = [],[]
    for index,(image,vec,ident) in enumerate(zip(images,vectors,ids)):
        ctx.check()
        score_grid = nearest(vec,memory).reshape(shape)
        height,width = image.height,image.width
        dense = cv2.resize(score_grid,(width,height),interpolation=cv2.INTER_LINEAR)
        colors = cv2.cvtColor(cv2.applyColorMap(np.clip(dense/(threshold*1.5)*255,0,255).astype(np.uint8),
                                               cv2.COLORMAP_INFERNO),cv2.COLOR_BGR2RGB)
        heat = save_image(ctx,Image.fromarray(colors),f"heatmap-{index+1}.png","heatmap")
        boxes = []
        count,_,stats,_ = cv2.connectedComponentsWithStats((dense>=threshold).astype(np.uint8))
        for x,y,w,h,area in stats[1:count]:
            if area>=max(16,width*height*0.0005):
                boxes.append({"box":[int(x),int(y),int(x+w),int(y+h)],"area_pixels":int(area)})
        peak = float(np.max(score_grid))
        result.append({"source_artifact_id":ident,"heatmap_id":heat["id"],"score":peak,
                       "anomaly":peak>=threshold,"regions":boxes,"width":width,"height":height})
        artifacts.append(heat)
    data = {**metrics,"project":project,"threshold":threshold,"inspection_model_id":args.model_id,"samples":result,
            "reference_ids":reference_ids,
            "anomalies":sum(row["anomaly"] for row in result)}
    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(["artifact_id","score","threshold","anomaly","regions"])
    writer.writerows((row["source_artifact_id"],row["score"],threshold,row["anomaly"],len(row["regions"])) for row in result)
    return ToolResult(kind="inspection",data=data,artifacts=[*artifacts,save_json(ctx,"inspection.json",data),
               ctx.save("inspection.csv","text/csv","structured",output.getvalue().encode())])


def tools(bank):
    return [
        Tool("train_inspection","Build normal patch bank","Fit and save a reusable feature bank from normal product samples.",
             TrainArgs,("image",),lambda c,a:fit(c,a,bank),("inspection_model","structured"),"mobilenet","CPU / CUDA",150),
        Tool("inspect_samples","Inspect product samples","Find patches differing from a saved normal reference bank.",
             InspectArgs,("image","inspection_model"),lambda c,a:inspect(c,a,bank),
             ("heatmap","structured"),"mobilenet","CPU / CUDA",180),
    ]
