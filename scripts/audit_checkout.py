"""Scan reachable tracked blobs for likely secrets without echoing matched content."""
import re
import subprocess
from pathlib import PurePosixPath

TOKEN_PATTERNS = [
    re.compile(rb"\bsk[-_]([a-zA-Z0-9_-]{25,})\b"),
    re.compile(rb"\b(?:ghp_|gho_|github_pat_|hf_)[A-Za-z0-9_]{25,}\b"),
    re.compile(rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(rb"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"),
    re.compile(rb"(?im)^(?:LLM|VLM|DEEPSEEK)_API_KEY\s*=\s*[\w-]{24,}\s*$"),
]
BLOCKED_NAMES = {".env", "studio-settings.json", "studio.sqlite3"}


def git(*args):
    return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL)


def main():
    matches = []
    blobs = {}
    for commit in git("rev-list", "--all").decode().splitlines():
        for row in git("ls-tree", "-rz", commit).split(b"\0"):
            if not row:
                continue
            meta, path = row.split(b"\t", 1)
            _, kind, identity = meta.decode().split()
            if kind == "blob":
                blobs.setdefault(identity, (commit, path.decode("utf-8", errors="replace")))
    for row in git("ls-files", "-s", "-z").split(b"\0"):
        if row:
            meta, path = row.split(b"\t", 1)
            _, identity, _ = meta.decode().split()
            blobs.setdefault(identity, ("index", path.decode("utf-8", errors="replace")))
    checked = 0
    for identity, (commit, path) in blobs.items():
        file = PurePosixPath(path)
        if file.name in BLOCKED_NAMES:
            matches.append((commit[:12], path, "private filename"))
            continue
        if file.suffix in {".png", ".jpg", ".jpeg", ".mp4", ".webp", ".webm", ".gif", ".svg"}:
            continue
        size = int(git("cat-file", "-s", identity))
        if size > 8*1024**2:
            continue
        content = git("cat-file", "blob", identity)
        checked += 1
        if b"\0" not in content and any(pattern.search(content) for pattern in TOKEN_PATTERNS):
            matches.append((commit[:12], path, "token-shaped text"))
    print(f"Scanned {checked} text-sized tracked blobs across reachable history and the index.")
    for commit, path, reason in matches:
        print(f"{commit}\t{path}\t{reason}")
    if matches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
