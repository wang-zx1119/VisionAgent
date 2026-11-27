import base64
import os
import shutil
import subprocess
from collections import Counter
from contextlib import contextmanager
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import cv2
import numpy as np
from PIL import Image
from pydantic import Field

from .contracts import Arguments, DetectArgs, ToolResult
from .media import image_bytes, open_video, video_info
from .models import ModelError
from .tools import Tool
from .vision2d import detect_candidates, save_image, save_json


class VideoArgs(Arguments):
    start: float = Field(default=0, ge=0, le=86400)
    end: float | None = Field(default=None, gt=0, le=86400)
    samples: int = Field(default=8, ge=2, le=32)
    method: Literal["uniform", "scene"] = "uniform"


class ClipArgs(VideoArgs):
    fps: float = Field(default=12, ge=1, le=30)
    width: int = Field(default=960, ge=160, le=1920)


class SemanticVideoArgs(VideoArgs):
    question: str = Field(default="Summarize the video.", min_length=1, max_length=900)


class TrackArgs(VideoArgs):
    labels: list[str] = Field(default_factory=list, max_length=15)
    fps: float = Field(default=8, ge=2, le=15)
    threshold: float = Field(default=0.25, ge=0.1, le=0.9)
    detector: Literal["ssdlite", "rt-detr"] = "ssdlite"
    line: tuple[float,float,float,float] = (0.5,0,0.5,1)
    region: tuple[float,float,float,float] | None = None


class TrafficStatsArgs(Arguments):
    window_seconds: float = Field(default=2, ge=0.5, le=360)


def positions(meta, args, fps=None, max_frames=360):
    start = int(args.start * meta["fps"])
    end = min(int(np.ceil(args.end * meta["fps"])),meta["frames"]) if args.end else meta["frames"]
    if not 0 <= start < end or start >= meta["frames"]:
        raise ValueError("The selected time range is outside the video.")
    if fps is None:
        return np.unique(np.linspace(start, end-1, args.samples, dtype=int)).tolist()
    step = max(1, round(meta["fps"] / fps))
    indices = range(start,end,step)
    if len(indices)>max_frames:
        raise ValueError(f"The selected range produces more than {max_frames} frames. Split into shorter time ranges.")
    return indices


def frames(ctx,args,fps=None,max_frames=360):
    _,path = ctx.get(args.artifact_id,"video")
    with open_video(path) as capture:
        meta = video_info(capture)
        selected = positions(meta,args,fps,max_frames)
        cursor = -1
        for index in selected:
            ctx.check()
            if cursor < 0 or index-cursor > 24:
                if index and not capture.set(cv2.CAP_PROP_POS_FRAMES,index):
                    raise ValueError("Video decoder could not seek to a requested position.")
            else:
                for _ in range(cursor+1,index):
                    if not capture.grab():
                        raise ValueError("Video decoder stopped before the selected time.")
            success,image = capture.read()
            if not success:
                raise ValueError("Video decoder stopped before the selected time.")
            cursor = index
            yield meta, index, len(selected), image


def sample_video(ctx,args):
    artifacts, timeline = [], []
    prior = None
    for meta,index,_,frame in frames(ctx,args):
        small = cv2.cvtColor(cv2.resize(frame,(96,54)),cv2.COLOR_BGR2HSV)
        histogram = cv2.calcHist([small],[0,1],None,[24,8],[0,180,0,256])
        cv2.normalize(histogram,histogram,alpha=1,norm_type=cv2.NORM_L1)
        change = cv2.compareHist(prior,histogram,cv2.HISTCMP_BHATTACHARYYA) if prior is not None else 0.0
        prior = histogram
        if args.method=="scene" and timeline and change<0.22:
            continue
        img = Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        img.thumbnail((1280,1280))
        asset = save_image(ctx,img,f"frame-{index:06d}.png","image")
        artifacts.append(asset)
        timeline.append({"frame":index,"seconds":index/meta["fps"],"change_score":change,"artifact_id":asset["id"]})
    data = {"source_artifact_id":args.artifact_id,"method":args.method,"frames":timeline}
    return ToolResult(kind="video",data=data,artifacts=[*artifacts,save_json(ctx,"sampled-frames.json",data)])


def ffmpeg_path():
    explicit = os.environ.get("VISIONAGENT_FFMPEG")
    path = explicit or shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError,RuntimeError) as error:
        raise ModelError("Install the video profile or set VISIONAGENT_FFMPEG.") from error


@contextmanager
def encoder(target,width,height,fps):
    args = [ffmpeg_path(),"-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","bgr24",
            "-s",f"{width}x{height}","-r",str(fps),"-i","pipe:0","-an","-c:v","libx264","-preset","fast",
            "-threads","3","-movflags","+faststart","-pix_fmt","yuv420p",str(target)]
    process = subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                               creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    try:
        yield process.stdin
        process.stdin.close()
        if process.wait(timeout=30):
            raise ValueError("FFmpeg could not encode an H.264 output.")
    except BrokenPipeError as error:
        raise ValueError("FFmpeg could not encode an H.264 output.") from error
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def clip_video(ctx,args):
    from contextlib import ExitStack

    with TemporaryDirectory(dir=ctx.store.root) as folder, ExitStack() as stack:
        target = Path(folder)/"clip.mp4"
        writer = None
        for meta,index,total,frame in frames(ctx,args,args.fps):
            if writer is None:
                width = int(min(meta["width"],args.width))//2*2
                height = max(2,round(meta["height"]*width/meta["width"])//2*2)
                actual_fps = meta["fps"]/max(1,round(meta["fps"]/args.fps))
                writer = stack.enter_context(encoder(target,width,height,actual_fps))
            writer.write(cv2.resize(frame,(width,height),interpolation=cv2.INTER_AREA).tobytes())
        stack.close()
        asset = ctx.save("clip.mp4","video/mp4","video",target.read_bytes())
    return ToolResult(kind="video",data={"source_artifact_id":args.artifact_id,"start":args.start,"frames":total,
                                        "width":width,"height":height,"fps":actual_fps,"audio":False},artifacts=[asset])


def side(a,b,p):
    product = (b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0])
    return (product > 0)-(product < 0)


def crossing(a,b,p,q):
    first, second = side(a,b,p),side(a,b,q)
    if first and second and first!=second and side(p,q,a)*side(p,q,b)<=0:
        return "negative_to_positive" if first<second else "positive_to_negative"
    return None


def in_region(box,point):
    return box is not None and box[0]<=point[0]<=box[2] and box[1]<=point[1]<=box[3]


def track_video(ctx,args,models,bank):
    from contextlib import ExitStack
    try:
        from supervision import ByteTrack, Detections as SupervisionDetections
    except ImportError as error:
        raise ModelError("Install the video profile to use ByteTrack.") from error
    if any(value<0 or value>1 for value in args.line) or args.line[:2]==args.line[2:]:
        raise ValueError("Counting line requires two different normalized endpoints.")
    if args.region and (not 0<=args.region[0]<args.region[2]<=1 or not 0<=args.region[1]<args.region[3]<=1):
        raise ValueError("Counting region must be normalized xyxy.")
    trajectories, seen, line_last, events, occupancy = {},set(),{},[],[]
    classes = {}
    params = DetectArgs(artifact_id=args.artifact_id,labels=args.labels,threshold=args.threshold)
    with TemporaryDirectory(dir=ctx.store.root) as folder, ExitStack() as stack:
        target = Path(folder)/"tracked.mp4"
        writer = None
        for step,(meta,index,total,frame) in enumerate(frames(ctx,args,args.fps,240)):
            if writer is None:
                width = max(2,min(meta["width"],960)//2*2)
                height = max(2,round(meta["height"]*width/meta["width"])//2*2)
                fps = meta["fps"]/max(1,round(meta["fps"]/args.fps))
                tracker = ByteTrack(frame_rate=round(fps),track_activation_threshold=max(args.threshold,0.25))
                writer = stack.enter_context(encoder(target,width,height,fps))
                ax,ay,bx,by = args.line
                a,b = (round(ax*width),round(ay*height)),(round(bx*width),round(by*height))
                region = tuple(round(value*(width if i%2==0 else height)) for i,value in enumerate(args.region)) if args.region else None
                first_frame = index
            frame = cv2.resize(frame,(width,height),interpolation=cv2.INTER_AREA)
            image = Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            detections = models.predict(image,params) if args.detector=="ssdlite" else detect_candidates(bank,image,params,"rt-detr")[0]
            for row in detections.detections:
                classes.setdefault(row.label,len(classes))
            inp = SupervisionDetections(xyxy=np.array([r.box for r in detections.detections],dtype=np.float32).reshape(-1,4),
                confidence=np.array([r.confidence for r in detections.detections],dtype=np.float32),
                class_id=np.array([classes[r.label] for r in detections.detections],dtype=int))
            tracked = tracker.update_with_detections(inp)
            timestamp = index/meta["fps"]
            within = 0
            for box,track_id,class_id in zip(tracked.xyxy,tracked.tracker_id,tracked.class_id):
                key = int(track_id)
                x1,y1,x2,y2 = map(int,box)
                label = list(classes)[int(class_id)]
                center = ((x1+x2)//2,(y1+y2)//2)
                is_inside = in_region(region,center)
                within += int(is_inside)
                path = trajectories.setdefault(key,{"track_id":key,"label":label,"observations":[],"length_pixels":0})
                points = path["observations"]
                if points:
                    previous = points[-1]["center"]
                    path["length_pixels"] += hypot(center[0]-previous[0],center[1]-previous[1])
                    if is_inside != in_region(region,previous):
                        events.append({"type":"enter" if is_inside else "exit","track_id":key,"seconds":timestamp})
                if side(a,b,center):
                    previous_on_side = line_last.get(key)
                    direction = crossing(a,b,previous_on_side,center) if previous_on_side else None
                    if direction and key not in seen:
                        seen.add(key)
                        events.append({"type":"cross","track_id":key,"seconds":timestamp,"direction":direction})
                    line_last[key] = center
                points.append({"seconds":timestamp,"frame":index,"center":center,"box":[x1,y1,x2,y2]})
                cv2.rectangle(frame,(x1,y1),(x2,y2),(111,209,154),2)
                cv2.putText(frame,f"{label} #{key}",(x1,max(15,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,0.55,(233,249,190),2)
                if len(points)>1:
                    cv2.polylines(frame,[np.array([p["center"] for p in points[-50:]],dtype=np.int32)],False,(127,194,251),2)
            occupancy.append({"seconds":timestamp,"region_count":within,"visible_tracks":len(tracked)})
            cv2.line(frame,a,b,(238,164,103),2)
            if region:
                cv2.rectangle(frame,region[:2],region[2:],(175,136,192),1)
            writer.write(frame.tobytes())
            if step%5==0 or step+1==total:
                ctx.emit("progress",{"name":"track_video","stage":"ByteTrack","done":step+1,"total":total})
        stack.close()
        asset = ctx.save("tracked.mp4","video/mp4","video",target.read_bytes())
    for path in trajectories.values():
        path["first_seconds"] = path["observations"][0]["seconds"]
        path["last_seconds"] = path["observations"][-1]["seconds"]
        elapsed = path["last_seconds"]-path["first_seconds"]
        path["mean_pixels_per_second"] = path["length_pixels"]/elapsed if elapsed else None
    summary = {"source_artifact_id":args.artifact_id,"annotated_id":asset["id"],"width":width,"height":height,
               "fps":fps,"start_seconds":first_frame/meta["fps"],"tracking_model":"Supervision ByteTrack 0.26.1",
               "detector":detections.model,"device":detections.device,"tracks":len(trajectories),"crossings":len(seen),
               "directions":dict(Counter(row["direction"] for row in events if row["type"]=="cross")), "units":"pixels"}
    timeline = save_json(ctx,"tracks.json",{**summary,"trajectories":list(trajectories.values()),
                                             "events":events,"occupancy":occupancy},"tracks_data")
    return ToolResult(kind="video",data={**summary,"track_artifact_id":timeline["id"],"events":events[:200]},
                      artifacts=[asset,timeline])


def tracking_stats(ctx,args):
    from .vision2d import read_json

    result = read_json(ctx,args.artifact_id,"tracks_data")
    windows = {}
    for row in result["occupancy"]:
        start = round(int(row["seconds"]/args.window_seconds)*args.window_seconds,3)
        window = windows.setdefault(start,{"from":start,"to":start+args.window_seconds,"max_visible":0,"max_region":0})
        window["max_visible"] = max(window["max_visible"],row["visible_tracks"])
        window["max_region"] = max(window["max_region"],row["region_count"])
    data = {"source_artifact_id":args.artifact_id,"windows":list(windows.values()),"directions":result["directions"]}
    return ToolResult(kind="table",data=data,artifacts=[save_json(ctx,"traffic-summary.json",data)])


def video_semantics(ctx,args,vlm):
    content = [{"type":"text","text":"Analyze these sampled video frames. Cite timestamps for scenes and events. "
                "Do not infer exact event boundaries between samples. User question: " + args.question}]
    evidence = []
    for meta,index,_,frame in frames(ctx,args.model_copy(update={"samples":min(args.samples,8)})):
        seconds = index/meta["fps"]
        image = Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        image.thumbnail((720,720))
        asset = save_image(ctx,image,f"evidence-{index:06d}.png","image")
        evidence.append({"seconds":seconds,"frame":index,"artifact":asset})
        encoded = base64.b64encode(image_bytes(image,"JPEG")).decode("ascii")
        content += [{"type":"text","text":f"{seconds:.3f} seconds"},
                    {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+encoded}}]
    turn = vlm.complete([{"role":"user","content":content}],[],lambda _:None,ctx.check)
    ctx.emit("usage",{"stage":"vlm",**turn.usage})
    return ToolResult(kind="report",data={"description":turn.text[:8000],
                      "evidence":[{"seconds":item["seconds"],"frame":item["frame"],
                                   "artifact_id":item["artifact"]["id"]} for item in evidence]},
                      artifacts=[item["artifact"] for item in evidence])


def tools(models,bank,vlm):
    items = [
        Tool("sample_video","Sample video","Uniform samples or scene-change candidates with timestamps.",
             VideoArgs,("video",),sample_video,("image","structured"),resources="CPU",timeout=120),
        Tool("clip_video","Export clip","Cut a time range and change output resolution or sample rate.",
             ClipArgs,("video",),clip_video,("video",),"FFmpeg","CPU",180),
        Tool("track_video","Track and count video objects","ByteTrack with normalized line or region, direction and trajectories.",
             TrackArgs,("video",),lambda c,a:track_video(c,a,models,bank),("video","tracks_data"),"ByteTrack","CPU / CUDA",480),
        Tool("video_count_windows","Summarize track counts","Aggregate region occupancy and direction from tracks JSON.",
             TrafficStatsArgs,("tracks_data",),tracking_stats,("structured",)),
    ]
    if vlm:
        items.append(Tool("summarize_video","Summarize sampled video","Send up to eight timestamped frames to the configured VLM.",
                          SemanticVideoArgs,("video",),lambda c,a:video_semantics(c,a,vlm),("image",),"VLM","remote",130))
    return items
