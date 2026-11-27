"""Render the checked-in read-only Benchmark Viewer index from measured files."""
import json
from pathlib import Path
from shutil import copyfile

RAW = Path("var/step4")
PUBLIC = Path("benchmarks/results")


def main():
    PUBLIC.mkdir(parents=True, exist_ok=True)
    entries = [
        ("inference.json", "Backend microbenchmark", "inference.json"),
        ("agent-pilot.json", "DeepSeek pilot", "agent-pilot.json"),
        ("agent-video.json", "DeepSeek video follow-up", "agent-video.json"),
        ("agent-comparison.json", "Agent baselines", "agent-comparison.json"),
        ("agent-fixed.json", "Full offline fixed catalog", "agent-fixed.json"),
        ("agent-fixed-recheck.json", "Fixed input binding retest", "agent-fixed-recheck.json"),
        ("coco.json", "COCO validation subset", "coco/results.json"),
        ("coco-masks.json", "COCO mask subset", "coco/masks.json"),
        ("lvis.json", "LVIS novel category prompts", "lvis/results.json"),
        ("mot.json", "MOT17 pedestrian track quality", "mot/results.json"),
        ("mvtec.json", "MVTec AD bottle subset", "mvtec/results.json"),
        ("middlebury.json", "Middlebury relative depth", "middlebury/results.json"),
        ("sfm.json", "South Building sparse reconstruction", "sfm/results.json"),
        ("scheduler.json", "RTX 3060 scheduler comparison", "scheduler.json"),
        ("stress.json", "Queued stability", "stress.json"),
        ("soak.json", "Warm-worker soak", "soak.json"),
        ("followup.json", "Artifact reuse and replan", "followup.json"),
        ("restart.json", "Process recovery", "restart.json"),
        ("verification.json", "Verifier ablation", "verification.json"),
        ("online-budget.json", "Usage and cost summary", "online-budget-summary.json"),
        ("deepseek-probes.json", "Live provider probes", "deepseek-probes.json"),
        ("demos.json", "Seven local product workflows", "demos.json"),
    ]
    rows, data, failures = [], [], []
    for name, label, source in entries:
        path = RAW/source
        if not path.is_file():
            continue
        result = json.loads(path.read_text(encoding="utf-8-sig"))
        data.append({"id": name, "label": label})
        (PUBLIC/name).write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        if name=="inference.json":
            for variant, record in result["variants"].items():
                timing = record.get("transfer_and_forward")
                if timing:
                    rows.append({"id": variant, "group": label, "samples": timing["n"], "p50_ms": timing["p50_ms"],
                                 "p95_ms": timing["p95_ms"], "peak_mib": record.get("peak_allocated_mib"),
                                 "note": "MobileNetV3 FP32 model-forward with transfers"})
        elif name.startswith("agent-"):
            for variant, record in result["groups"].items():
                rows.append({"id": variant, "group": label, "samples": record["evaluated"],
                             "passed": record["metrics"]["success"]["passed"], "tokens": record["tokens"],
                             "p50_ms": record["p50_ms"], "p95_ms": record["p95_ms"]})
            for item in result["rows"]:
                if item.get("success") is False:
                    failures.append({"id": item["id"]+" · "+item["mode"], "group": label, "detail": item.get("error") or "Scoring criteria not met"})
        elif name in {"scheduler.json", "stress.json", "soak.json"}:
            for record in result["groups"]:
                rows.append({"id": record["strategy"], "group": label, "samples": record["finished"],
                             "passed": record["verified"], "peak_mib": record["peak_allocated_mib"],
                             "p50_ms": record["latency"]["p50_ms"], "p95_ms": record["latency"]["p95_ms"],
                             "note": f"{record['model_counts']['hits']} model hits · {record['model_counts']['evictions']} evictions"})
        elif name=="coco.json":
            for variant, record in result["variants"].items():
                rows.append({"id": variant, "group": label, "samples": record["input_count"], "p50_ms": record["p50_ms"],
                             "p95_ms": record["p95_ms"], "note": f"bbox AP {record['bbox_ap']:.3f}"})
        elif name=="coco-masks.json":
            rows.append({"id": "SSDLite + SAM 2.1", "group": label, "samples": result["case_count"],
                         "note": f"mask AP {result['mask_ap']:.3f}"})
        elif name=="lvis.json":
            rows.append({"id": "Grounding DINO", "group": label, "samples": result["case_count"],
                         "p50_ms": result["latency"]["p50_ms"], "p95_ms": result["latency"]["p95_ms"],
                         "note": f"bbox AP {result['quality']['AP']:.3f}"})
        elif name=="mot.json":
            rows.append({"id": "SSDLite + ByteTrack", "group": label, "samples": result["case_count"],
                         "note": f"HOTA {result['hota']:.3f} · IDF1 {result['idf1']:.3f}"})
        elif name=="sfm.json":
            rows.append({"id": "PyCOLMAP CPU", "group": label, "samples": result.get("supplied_images"),
                         "passed": result.get("registered_images"), "note": result.get("status")})
        elif name=="mvtec.json":
            rows.append({"id": "MobileNetV3 patch bank", "group": label, "samples": result["test_count"],
                         "note": f"image AUROC {result['image_auroc']:.3f}"})
        elif name=="online-budget.json":
            rows.append({"id": "DeepSeek Flash", "group": label, "samples": result["requests"],
                         "tokens": result["estimated_tokens"].get("total_tokens"),
                         "cny": result["estimated_or_reserved_cny"], "note": "Peak-rate estimate and reservations"})
    report = {"schema": 1, "title": "VisionAgent-Bench", "environment": "Windows 11 · i7-12700H · RTX 3060 Laptop 6 GiB",
              "measured_at": "2026-11-27", "rows": rows, "data": data, "failures": failures}
    (PUBLIC/"index.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
