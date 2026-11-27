import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from apps.api.main import create_app
from visionagent.catalog import MODELS, installed
from visionagent.config import Settings

TESTS = [
    ("detect_rt_detr","rt-detr",{}), ("detect_open_vocab","grounding-dino",{"queries":["cat","person"]}),
    ("segment_instances","sam2",{"boxes":[[475,10,959,479]]}), ("estimate_depth","depth-anything",{}),
    ("classify_image","mobilenet",{}), ("detect_pose","keypoint-rcnn",{}), ("read_text",None,{}),
    ("estimate_camera_geometry","moge2",{}),
]


def request(client, session, tool, params, ids):
    base=f"/api/sessions/{session}"
    task=client.post(base+"/tasks",json={"prompt":tool,"tool":tool,"parameters":params,"input_ids":ids})
    task.raise_for_status()
    route=base+"/tasks/"+task.json()["id"]
    stream=client.get(route+"/events")
    results=[json.loads(line[6:]) for line in stream.text.splitlines()
             if line.startswith("data: {") and line!="data: {}"]
    response=client.get(route).json()
    return response,[event["payload"] for event in results if event["type"] in {"tool_result","tool_error"}]


def run(cfg,output,selected):
    evidence={}
    with TestClient(create_app(cfg,serve_web=False)) as client:
        session=client.post("/api/sessions",json={"title":"real-model verification"}).json()["id"]
        base=f"/api/sessions/{session}/media"
        photo=Path("examples/sample.jpg").read_bytes()
        image=client.post(base+"?filename=sample.jpg",content=photo).json()["id"]
        for tool,name,arguments in TESTS:
            if selected and tool not in selected:
                continue
            if name and not installed(cfg.weights.parent,MODELS[name]):
                evidence[tool]={"status":"not installed"}
                continue
            evidence[tool]=[]
            for _ in range(2):
                task,results=request(client,session,tool,{**arguments,"artifact_id":image},[image])
                out=results[-1] if results else {}
                data=out.get("result",{}).get("data",{})
                result={k:data[k] for k in ("width","height","model","version","precision","device","load_ms",
                         "inference_ms","peak_vram_mb","peak_reserved_mb","fallback","counts","scale",
                         "point_count","valid_pixels","intrinsics_normalized") if k in data}
                result.update(status=task["status"],error=task["error"])
                for key in ("detections","instances","people","predictions","regions"):
                    if key in data:
                        result[key+"_count"]=len(data[key])
                evidence[tool].append(result)
                print(tool,json.dumps(result,ensure_ascii=True),flush=True)
                if task["status"]!="completed":
                    break
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(evidence,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--device",choices=("cpu","cuda-low","cuda","auto"),default="cuda-low")
    parser.add_argument("--output",type=Path,default=Path("var/step2-vision-models.json"))
    parser.add_argument("--tool",action="append",choices=[row[0] for row in TESTS])
    args=parser.parse_args()
    with TemporaryDirectory(prefix="model-check-",dir=Path("var")) as folder:
        run(Settings.from_env().model_copy(update={"data_dir":Path(folder),"device":args.device}),args.output,args.tool)
