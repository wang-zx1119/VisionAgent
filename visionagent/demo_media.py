from pathlib import Path

from .demo_plans import DEMOS

DEMO_FILES = {
    "objects": ("sample.jpg",),
    "traffic": ("traffic.mp4",),
    "room": ("room.jpg",),
    "nearest": ("room.jpg",),
    "sfm": ("view-1.jpg","view-2.jpg","view-3.jpg","view-4.jpg","view-5.jpg"),
    "inspection": ("normal-1.jpg","normal-2.jpg","normal-3.jpg","inspection-1.jpg","inspection-2.jpg"),
    "dataset": ("sample.jpg","dataset-view.jpg"),
}


def demo_asset(name):
    if name not in {item for files in DEMO_FILES.values() for item in files}:
        return None
    for root in (Path("examples"),Path("var/fixtures")):
        path = root/name
        if path.is_file() and not path.is_symlink() and path.stat().st_size:
            return path
    return None


def manifest():
    return [{"id":ident,"title":title,"ready":all(demo_asset(name) for name in DEMO_FILES[ident]),
             "files":[{"name":name,"url":f"/api/demo-media/{name}"} for name in DEMO_FILES[ident]]}
            for ident,title in DEMOS.items()]
