import argparse

from visionagent.catalog import MODELS, download
from visionagent.config import Settings


def main():
    parser = argparse.ArgumentParser(description="Download pinned optional VisionAgent weights.")
    parser.add_argument("model", choices=MODELS, nargs="+")
    args = parser.parse_args()
    root = Settings.from_env().weights.parent
    for name in args.model:
        print(f"Installing {MODELS[name].title} …", flush=True)
        download(root, MODELS[name], lambda progress: None)
        print(f"Ready: {name}", flush=True)


if __name__ == "__main__":
    main()
