import argparse
import hashlib
import shutil
import tempfile
from time import sleep
from pathlib import Path

import httpx

from visionagent.config import WEIGHTS_NAME, WEIGHTS_URL

SHA256 = "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify the default SSDLite checkpoint.")
    parser.add_argument("--output", type=Path, default=Path("var/models") / WEIGHTS_NAME)
    parser.add_argument("--source", type=Path, help="Use a local copy only if its pinned SHA-256 matches.")
    args = parser.parse_args()
    output = args.output
    if output.exists() and digest(output) == SHA256:
        print(f"Checkpoint verified: {output}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as target:
        tmp = Path(target.name)
    try:
        if args.source:
            shutil.copyfile(args.source, tmp)
        else:
            for attempt in range(3):
                try:
                    with httpx.stream("GET", WEIGHTS_URL, follow_redirects=True, timeout=60) as response:
                        response.raise_for_status()
                        count = 0
                        with tmp.open("wb") as target:
                            for block in response.iter_bytes():
                                count += len(block)
                                if count > 30*1024**2:
                                    raise ValueError("Checkpoint exceeded its maximum size.")
                                target.write(block)
                    break
                except httpx.HTTPError as error:
                    if attempt == 2:
                        raise SystemExit(f"Checkpoint download failed ({type(error).__name__}). Use --source with a verified local copy.") from None
                    sleep(0.6 * 2**attempt)
        if digest(tmp) != SHA256:
            raise SystemExit("Checkpoint SHA-256 did not match.")
        tmp.replace(output)
        print(f"Checkpoint downloaded and verified: {output}")
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
