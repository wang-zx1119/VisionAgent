import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path

import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

from visionagent.video import ffmpeg_path

ROOT = Path("var/fixtures")


def catalog_image(name):
    stem = hashlib.md5(name.encode(),usedforsecurity=False).hexdigest()
    return f"https://upload.wikimedia.org/wikipedia/commons/{stem[0]}/{stem[:2]}/{name}"


def fetch(url,path,limit=64_000_000):
    if path.is_file():
        return
    with tempfile.NamedTemporaryFile(dir=ROOT,delete=False) as temporary:
        scratch = Path(temporary.name)
    try:
        with httpx.stream("GET",url,follow_redirects=True,timeout=45,
                          headers={"User-Agent":"VisionAgent Studio engineering demo"}) as response:
            response.raise_for_status()
            count = 0
            with scratch.open("wb") as stream:
                for block in response.iter_bytes():
                    count += len(block)
                    if count>limit:
                        raise ValueError("Demo asset exceeds limit.")
                    stream.write(block)
        scratch.replace(path)
    finally:
        scratch.unlink(missing_ok=True)


def industrial():
    for index in range(5):
        rng=np.random.default_rng(index)
        canvas=Image.new("RGB",(640,420),"#33383c")
        draw=ImageDraw.Draw(canvas)
        draw.rounded_rectangle((75,45,565,375),radius=36,fill="#b4b9bc",outline="#e3e7ea",width=8)
        draw.rounded_rectangle((120,85,520,335),radius=32,outline="#838c92",width=4)
        for x,y in ((142,108),(500,108),(142,310),(500,310),(320,210)):
            radius=37 if x==320 else 23
            draw.ellipse((x-radius,y-radius,x+radius,y+radius),fill="#454b4e",outline="#e2e5e8",width=4)
        for y in range(141,274,12):
            draw.line((183,y,235,y),fill="#9ba1a5",width=3)
            draw.line((405,y,461,y),fill="#9ba1a5",width=3)
        if index==4:
            draw.polygon([(187,259),(223,166),(277,146),(252,222),(262,266)],fill="#8e4734")
            draw.line([(197,259),(218,205),(247,190),(266,151)],fill="#dd8b60",width=11)
        array=np.array(canvas,dtype=np.int16)
        array=np.clip(array+rng.normal(0,2+index/5,array.shape).astype(np.int16),0,255).astype(np.uint8)
        name=f"normal-{index+1}.jpg" if index<3 else f"inspection-{index-2}.jpg"
        Image.fromarray(array).save(ROOT/name,quality=93)


def prepare(local_only, traffic_source=None):
    ROOT.mkdir(parents=True,exist_ok=True)
    industrial()
    with Image.open("examples/sample.jpg") as image:
        ImageEnhance.Brightness(image).enhance(.84).save(ROOT/"dataset-view.jpg",quality=94)
    if local_only:
        return
    room=ROOT/"room-original.jpg"
    fetch(catalog_image("Living_room_(Unsplash).jpg"),room)
    with Image.open(room) as image:
        image.thumbnail((1280,1280))
        image.convert("RGB").save(ROOT/"room.jpg",quality=91)
    traffic=traffic_source or ROOT/"traffic.webm"
    if not traffic_source:
        fetch(catalog_image("Street_traffic.webm"),traffic)
    subprocess.run([ffmpeg_path(),"-hide_banner","-loglevel","error","-y","-i",str(traffic),"-t","8",
                    "-vf","scale=960:-2","-an","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",
                    str(ROOT/"traffic.mp4")],check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Prepare local demonstration fixtures.")
    parser.add_argument("--local-only",action="store_true")
    parser.add_argument("--traffic-source",type=Path)
    args = parser.parse_args()
    prepare(args.local_only,args.traffic_source)
