"""Package genuine Studio captures into the Porcelain README media set."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path("docs/assets")
SHOTS = {
    "home-1440x900.png": "studio-home",
    "home-dark.png": "studio-dark",
    "live-agent.png": "visual-workspace",
    "depth.png": "depth",
    "point-cloud.png": "spatial-intelligence",
    "workflow.png": "workflow-editor",
    "workflow-replan.png": "workflow-recovery",
    "resources-loaded.png": "resources",
    "benchmark.png": "benchmark",
    "image-detection.png": "detection",
    "segmentation.png": "segmentation",
    "models.png": "models",
    "tracking-public.png": "tracking",
}


def font(size, serif=False, bold=False):
    names = ("georgiab.ttf" if bold else "georgia.ttf", "DejaVuSerif-Bold.ttf" if bold else "DejaVuSerif.ttf"
             ) if serif else ("segoeuib.ttf" if bold else "segoeui.ttf", "DejaVuSans.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def frames(captures, files, width):
    for name in files:
        with Image.open(captures/name) as source:
            image = source.convert("RGB")
            image.thumbnail((width, width))
            yield image


def social(screenshot):
    out = Image.new("RGB", (1280,640), "#F7F4EE")
    draw = ImageDraw.Draw(out)
    blue = "#5D82A6"
    draw.line([(66,73),(88,112),(110,73),(97,73),(88,93),(79,73),(66,73)], fill=blue, width=4, joint="curve")
    draw.ellipse((84,65,92,73), fill=blue)
    draw.text((63,147), "VisionAgent", fill="#262521", font=font(61, serif=True, bold=True))
    draw.text((67,231), "From visual perception", fill="#4A6F92", font=font(26, serif=True))
    draw.text((67,269), "to spatial intelligence.", fill="#4A6F92", font=font(26, serif=True))
    draw.line((67,339,375,339), fill="#DEDAD2", width=1)
    draw.text((67,371), "DAG execution · 3D geometry", fill="#6E6A63", font=font(16))
    draw.text((67,403), "Local computer vision", fill="#6E6A63", font=font(16))
    hero = screenshot.copy()
    hero.thumbnail((800,490))
    x,y=447,(640-hero.height)//2
    draw.rounded_rectangle((x-6,y-6,x+hero.width+6,y+hero.height+6), radius=9, fill="#DEDAD2")
    out.paste(hero,(x,y))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screens", type=Path, default=Path("var/step4-screens"))
    args = parser.parse_args()
    for folder in ("screenshots","demos","branding"):
        (ROOT/folder).mkdir(parents=True, exist_ok=True)
    for name, destination in SHOTS.items():
        image = next(frames(args.screens, (name,), 1440))
        image.save(ROOT/"screenshots"/f"{destination}.webp", quality=82, method=6)
    screenshot = next(frames(args.screens, ("live-agent.png",), 1440))
    social(screenshot).save(ROOT/"branding"/"social-preview.png", optimize=True)
    demos = {
        "agent-run": ["live-dag.png","live-agent.png"],
        "spatial-run": ["depth.png","point-cloud.png","workflow.png"],
        "recovery": ["workflow-replan.png","resources-loaded.png"],
    }
    for name, inputs in demos.items():
        shots = [image.quantize(colors=128) for image in frames(args.screens, inputs, 960)]
        shots[0].save(ROOT/"demos"/f"{name}.gif", save_all=True, append_images=shots[1:], loop=0,
                      optimize=True, duration=1700)


if __name__ == "__main__":
    main()
