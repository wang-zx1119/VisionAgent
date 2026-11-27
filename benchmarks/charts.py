"""Generate compact Porcelain charts from the measured benchmark JSON."""
import html
import json
from pathlib import Path

ROOT = Path("benchmarks/results")
OUT = Path("docs/assets/benchmark")


def chart(title, subtitle, labels, values, unit, filename):
    width, height = 790, 122+len(labels)*55
    max_value = max(values)
    text = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" role="img" aria-label="{html.escape(title)}">',
            f'<rect width="{width}" height="{height}" rx="14" fill="#F7F4EE"/>',
            '<g font-family="Segoe UI, Arial, sans-serif" fill="#262521">',
            f'<text x="27" y="40" font-size="25" fill="#262521" font-family="Georgia, serif">{html.escape(title)}</text>',
            f'<text x="28" y="66" font-size="13" fill="#6E6A63">{html.escape(subtitle)}</text>']
    for index, (label, value) in enumerate(zip(labels, values)):
        y = 99 + index*55
        color = "#6E8B74" if index == len(labels)-1 else "#5D82A6"
        text.extend([f'<text x="28" y="{y+16}" font-size="14">{html.escape(label)}</text>',
                     f'<rect x="216" y="{y}" width="{450*value/max_value:.2f}" height="21" rx="4" fill="{color}"/>',
                     f'<text x="682" y="{y+16}" font-size="14">{value:.2f} {unit}</text>'])
    text.append("</g></svg>")
    (OUT/filename).write_text("\n".join(text)+"\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = json.loads((ROOT/"inference.json").read_bytes())
    selected = {key: values for key, values in raw["variants"].items() if values.get("transfer_and_forward")}
    chart("MobileNetV3 inference backends", "P50 · FP32 · RTX 3060 Laptop / i7-12700H · 30 samples per backend",
          [key.replace("_"," ").upper() for key in selected],
          [row["transfer_and_forward"]["p50_ms"] for row in selected.values()], "ms", "inference.svg")
    raw = json.loads((ROOT/"scheduler.json").read_bytes())["groups"]
    chart("Scheduler tail latency", "End-to-end P95 · RTX 3060 Laptop · 50 real local tasks per policy",
          [row["strategy"] for row in raw], [row["latency"]["p95_ms"] for row in raw], "ms", "scheduler.svg")


if __name__ == "__main__":
    main()
