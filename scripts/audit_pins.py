"""Compare Python core lock pins against the PyPI version metadata."""
import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx


def inspect(client, pin):
    name, version = pin
    row = {"name": name, "version": version}
    try:
        response = client.get(f"https://pypi.org/pypi/{name}/{version}/json")
        response.raise_for_status()
        row["ids"] = [entry["id"] for entry in response.json()["vulnerabilities"]]
    except (httpx.HTTPError, ValueError, KeyError):
        row["unavailable"] = True
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=Path("requirements.lock"))
    parser.add_argument("--output", type=Path, default=Path("var/step4/pin-audit.json"))
    args = parser.parse_args()
    pins = re.findall(r"^([\w.-]+)==([^\s;]+)", args.lock.read_text(encoding="utf-8-sig"), re.M)
    if not pins:
        parser.error("The lock file has no pinned dependencies.")
    with httpx.Client(timeout=12) as client, ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(lambda pin: inspect(client, pin), pins))
    available = sum(not row.get("unavailable", False) for row in rows)
    findings = [row for row in rows if row.get("ids")]
    report = {"source": "PyPI version JSON vulnerability metadata", "pins": len(rows),
              "available": available, "findings": findings, "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(f"PyPI metadata available for {available}/{len(rows)} pins. Findings on {len(findings)} pins.")
    if findings or available != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
