import json
import zipfile
from io import BytesIO
from pathlib import Path

import httpx

from visionagent.demo_media import DEMO_FILES, demo_asset


def results(stream):
    return [json.loads(line[6:]) for line in stream.splitlines()
            if line.startswith("data: {") and line!="data: {}"]


def verify_archive(body,format):
    with zipfile.ZipFile(BytesIO(body)) as packed:
        assert packed.testzip() is None
        files = set(packed.namelist())
        if format.startswith("coco"):
            for split in ("train","val","test"):
                data = json.loads(packed.read(f"annotations/{split}.json"))
                images = {image["id"]:image for image in data["images"]}
                categories = {item["id"] for item in data["categories"]}
                for image in images.values():
                    assert image["file_name"] in files
                for annotation in data["annotations"]:
                    image = images[annotation["image_id"]]
                    assert annotation["category_id"] in categories
                    x,y,w,h = annotation["bbox"]
                    assert x>=0 and y>=0 and w>0 and h>0 and x+w<=image["width"] and y+h<=image["height"]
                    if "segmentation" in annotation:
                        mask = annotation["segmentation"]
                        assert mask["size"]==[image["height"],image["width"]]
                        assert sum(mask["counts"])==image["height"]*image["width"]
        else:
            meta = json.loads(packed.read("data.yaml"))
            for name in files:
                if not name.endswith(".txt"):
                    continue
                assert name.replace("labels/","images/",1).replace(".txt",".jpg") in files
                for row in packed.read(name).decode().splitlines():
                    category,*positions = row.split()
                    assert 0<=int(category)<len(meta["names"])
                    assert all(0<=float(value)<=1 for value in positions)
                    assert len(positions)==4 if format=="yolo-detection" else len(positions)>=6 and len(positions)%2==0


def run(client, demo):
    filenames = DEMO_FILES[demo]
    paths = [demo_asset(name) for name in filenames]
    if not all(paths):
        return {"status":"missing demo media"}
    response = client.post("/api/sessions",json={"title":"Verification "+demo})
    response.raise_for_status()
    session = response.json()["id"]
    base = f"/api/sessions/{session}"
    upload = []
    for name,path in zip(filenames,paths):
        response = client.post(base+"/media",params={"filename":name},content=path.read_bytes())
        response.raise_for_status()
        upload.append(response.json()["id"])
    response = client.post(base+"/tasks",json={"demo":demo,"prompt":"Verify "+demo,"input_ids":upload})
    response.raise_for_status()
    route=base+"/tasks/"+response.json()["id"]
    stream=client.get(route+"/events")
    stream.raise_for_status()
    task=client.get(route).json()
    data = []
    dataset_id = None
    for event in results(stream.text):
        if event["type"]!="tool_result":
            continue
        item=event["payload"]["result"]
        details=item["data"]
        if event["payload"]["name"]=="auto_label_dataset":
            dataset_id = details["dataset_id"]
        benchmark={key:details[key] for key in (
            "device","model","version","precision","inference_ms","load_ms","peak_vram_mb","peak_reserved_mb","backend","profile","sam_image_cache_hit",
            "counts","total","tracks","crossings","directions","scale","geometry","point_count","relations",
            "registered_images","reprojection_error_pixels","anomalies","format","annotations"
        ) if key in details}
        if item["kind"]=="inspection" and "samples" in details:
            benchmark["scores"]=[{k:row[k] for k in ("score","anomaly")} for row in details["samples"]]
        if item["kind"]=="mask":
            benchmark["areas"]=[row["area_pixels"] for row in details["instances"]]
        if "objects" in details:
            benchmark["objects"] = [row["label"] for row in details["objects"]]
            if demo == "nearest":
                assert len(details["objects"]) == 3
                assert len(details["layout"]) == 3 and all(row["center_distance"] >= 0 for row in details["layout"])
                assert len([row for row in item["artifacts"] if row["kind"] == "point_cloud"]) == 4
        if "format" in details:
            artifact=next(row for row in item["artifacts"] if row["kind"]=="archive")
            archive=client.get(artifact["url"])
            archive.raise_for_status()
            verify_archive(archive.content,details["format"])
            benchmark["archive_validated"]=True
        data.append({"tool":event["payload"]["name"],"kind":item["kind"],**benchmark})
    if dataset_id and task["status"]=="completed":
        for format in ("coco-detection","yolo-detection"):
            queued = client.post(base+"/tasks",json={"tool":"export_dataset","prompt":format,"input_ids":[dataset_id],
                                 "parameters":{"artifact_id":dataset_id,"format":format}})
            queued.raise_for_status()
            stream = client.get(base+"/tasks/"+queued.json()["id"]+"/events")
            stream.raise_for_status()
            output = next(event["payload"]["result"] for event in results(stream.text) if event["type"]=="tool_result")
            archive = client.get(output["artifacts"][0]["url"])
            archive.raise_for_status()
            verify_archive(archive.content,format)
            data.append({"tool":"export_dataset","kind":"dataset","format":format,
                         "annotations":output["data"]["annotations"],"archive_validated":True})
    graph = client.get(route+"/graph")
    checkpoint = graph.json() if graph.is_success else {}
    return {"status":task["status"],"error":task["error"],"results":data,
            "versions":len(checkpoint.get("versions", [])),
            "nodes":{ident:{"state":node["state"],"elapsed_ms":node["payload"].get("elapsed_ms"),
                             "verification":node["payload"].get("verification")}
                     for ident,node in checkpoint.get("nodes", {}).items()}}


if __name__=="__main__":
    import argparse

    parser=argparse.ArgumentParser()
    parser.add_argument("demo",nargs="*",metavar="WORKFLOW")
    parser.add_argument("--url",default="http://127.0.0.1:8765")
    parser.add_argument("--output",type=Path,default=Path("var/step2-workflows.json"))
    args=parser.parse_args()
    if set(args.demo)-DEMO_FILES.keys():
        parser.error(f"Choose workflows from {', '.join(DEMO_FILES)}")
    evidence={}
    with httpx.Client(base_url=args.url,timeout=950,trust_env=False) as client:
        for demo in args.demo or DEMO_FILES:
            try:
                result=run(client,demo)
            except (httpx.HTTPError,AssertionError) as error:
                result={"status":"verification error","error":str(error)}
            evidence[demo]=result
            print(demo,json.dumps(result,ensure_ascii=True),flush=True)
    args.output.write_text(json.dumps(evidence,indent=2)+"\n",encoding="utf-8")
    if any(item["status"] != "completed" for item in evidence.values()):
        raise SystemExit(1)
