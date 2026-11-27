# VisionAgent-Bench results

Measured on Windows 11, i7-12700H, RTX 3060 Laptop 6 GiB, Python 3.12.16, Torch 2.10.0 + CUDA 12.8. P50 and P95 are empirical percentiles. The checked-in JSON preserves the samples, attempted failures and hardware metadata. Dataset media and weights stay in the ignored runtime directories. [Benchmark index](../benchmarks/results/index.json) · [Methodology](BENCHMARK_METHODOLOGY.md)

## Online agent

| Run | Passed | P50 / P95 | Notes |
| --- | ---: | ---: | --- |
| Live DeepSeek pilot | 7/8 | 16.61 / 32.36 s | Semantic verification ran in four cases. The video task stopped at the per-task token estimate. |
| Isolated video retest | 1/1 | Single sample | A 48,000-token task cap allowed the plan using sampled frames to complete. |
| Shared comparison | 3/3 fixed, 3/3 schema, 3/3 full | See recorded runs | Three representative cases scored on their artifacts and expected facts. |
| VLM-only facts | 1/2 | See recorded runs | One other shared case required a PLY and is outside the VLM-only scoring scope. |

The room request asked for the three nearest distinct objects. The live planner produced seven nodes and returned the scene and separate object geometry. In a follow-up, the second graph reused the earlier depth field and ran zero new depth nodes. A controlled bad crop caused a real DeepSeek replan and the revised graph completed. The initial pilot and later retest remain separate in the record. [Pilot](../benchmarks/results/agent-pilot.json) · [Video retest](../benchmarks/results/agent-video.json) · [Comparison](../benchmarks/results/agent-comparison.json) · [Reuse and correction](../benchmarks/results/followup.json)

## Scheduling

50 mixed tasks per policy after a warm-up pass, one measured request at a time, seed 82661, allocation budget 3,000 MiB. The workload alternated four vision models and CPU metadata. All outputs passed the runner's completion and readable-artifact checks.

| Policy | P50 ms | P95 ms | Tasks/min | Peak allocated MiB | Hits / misses / evictions |
| --- | ---: | ---: | ---: | ---: | ---: |
| No Cache | 934.45 | 2,311.61 | 53.47 | 1,515.62 | 0 / 40 / 40 |
| LRU | 728.77 | 3,014.94 | 56.38 | 1,751.10 | 22 / 18 / 18 |
| Resource-aware | 747.45 | 2,091.41 | 61.18 | 1,758.06 | 40 / 0 / 0 |

Resource-aware achieved about 8.5% higher throughput and 30.6% lower P95 than LRU for this mix. LRU retained a 19 ms median advantage. Step 3 recorded 3/12/12 hits/misses/evictions for both caching strategies on a different workload. Direct before/after speedup requires a matched rerun. [Raw scheduler run](../benchmarks/results/scheduler.json) · [Step 3 baseline](STEP3_BENCHMARK.md)

![Mixed workload end-to-end P95 on RTX 3060 Laptop](assets/benchmark/scheduler.svg)

## Inference backends

MobileNetV3 fixed FP32 input, 10 warm-ups and 30 timed samples per backend. Transfer-inclusive P50 in ms was PyTorch CPU **10.774**, PyTorch CUDA **14.125**, ORT CPU **2.635**, ORT CUDA **3.195**, and ORT CUDA with device bindings **2.957**. The trace attributed 122 kernels to CUDA. With TF32 disabled for the comparison, maximum absolute logit error was 3.576 × 10⁻⁵ and top-five indices matched. This is model-forward throughput and transfer behavior. [Raw timing, samples and numerical checks](../benchmarks/results/inference.json)

## Labeled visual data

| Dataset and scope | Configuration | Primary quality | Timing |
| --- | --- | --- | --- |
| COCO val2017, 100 images, 80 official categories | SSDLite | bbox AP .316, AP50 .482, AR .388, count MAE 4.72 | 37.33 / 45.83 ms P50/P95 |
| Same 100 images, eight fixed category prompts | Grounding DINO Fast | bbox AP .378, AP50 .469, AR .488 | 167.25 / 199.89 ms |
| Same prompts and images | Grounding DINO Balanced | bbox AP .409, AP50 .512, AR .512 | 250.51 / 283.78 ms |
| Same prompts and images | Grounding DINO Precise | bbox AP .501, AP50 .601, AR .620 | 374.90 / 2,179.28 ms |
| COCO val2017, 24 images | SSDLite proposals and SAM 2.1 | mask AP .277, AP50 .346, 62 masks, two legal empty results | See sample timings |
| Middlebury, three labeled stereo scenes | Depth Anything Fast / Balanced / Precise | AbsRel .0350 / .0296 / .0280, δ1 .9923 / .9955 / .9964 | See per-scene timings |
| Middlebury, same three scenes | MoGe-2 Fast / Balanced / Precise | aligned AbsRel .0248 / .0242 / .0236, unaligned .2014 / .2116 / .2255 | See per-scene timings |
| LVIS v1, 64 images, four non-COCO prompts | Grounding DINO Balanced | bbox AP .662, AP50 .792, 30/32 verified negatives empty at .30 | See sample timings |
| MOT17-05-DPM, frames 1–120 | SSDLite + ByteTrack | HOTA .388, IDF1 .450, MOTA .266, 4 ID switches | 4.59 pipeline FPS |
| COLMAP South Building, five views | PyCOLMAP CPU | 5/5 registered, 1,688 points, 0.242 px mean reprojection error | 26.15 s |
| MVTec AD bottle, 32 held-out images | MobileNetV3 patch nearest neighbors | image AUROC .990, pixel AUROC .977, F1 .958, defect IoU .427 | See sample timings |

DINO count MAE on the eight-category evaluation was 4.43, 4.57 and 4.51 for Fast, Balanced and Precise. SSDLite counted the 80-category set. COCO mask AP measures the joint proposal and segmentation pipeline. Middlebury evaluates scale-and-shift-aligned inverse depth on held-out valid pixels after a 20% alignment fit. It substitutes for NYU Depth V2. Source disparity values are read directly in pixels from the official PFM. MoGe-2's unaligned metric estimate worsened across the three profiles despite better aligned shape. The MOT17 ID count was 4 predicted and 17 labeled after TrackEval preprocessing. Counting-line ground truth was unavailable, so errors were measured as pedestrian count MAE per frame (5.49). MVTec uses disjoint eight-image reference and eight-image validation sets of normal samples. [COCO boxes](../benchmarks/results/coco.json) · [COCO masks](../benchmarks/results/coco-masks.json) · [Middlebury](../benchmarks/results/middlebury.json) · [MVTec AD](../benchmarks/results/mvtec.json) · [LVIS](../benchmarks/results/lvis.json) · [MOT17](../benchmarks/results/mot.json) · [SfM](../benchmarks/results/sfm.json)

The full offline catalog selected 60 cases. Initially 32/42 applicable cases passed, and 18 had no fixed workflow or were missing the OCR fixture. The report retains failures from missing fixture setup, tool arguments and visual facts. A focused binding retest passed image comparison and point-prompt segmentation. The box-prompt test still failed because its literal y=490 lies outside the 480-pixel fixture. The original evidence remains available. [Offline catalog](../benchmarks/results/agent-fixed.json) · [Binding retest](../benchmarks/results/agent-fixed-recheck.json)

Dataset scores apply only to these subsets. See the acceptance report for coverage and remaining release gates. [Acceptance](STEP4_ACCEPTANCE.md)

## Reproduce

Run from the repository root with models and demo media prepared for their corresponding profiles. The optional evaluators install separately from the base runtime. [Prepare fixtures](DEMO_GUIDE.md)

| Measurement | Command |
| --- | --- |
| Local case catalog | `python -m benchmarks.runner --url http://127.0.0.1:8775 --split all --mode fixed --output var/step4/agent-fixed.json` on an isolated test Studio |
| COCO boxes and masks | `python -m benchmarks.coco_subset` and `python -m benchmarks.coco_masks` |
| LVIS and MOT17 | `python -m benchmarks.lvis_subset` and `python -m benchmarks.mot_subset`, with evaluator packages `lvis==0.5.3` and `trackeval==1.3.0` available |
| Middlebury and sparse SfM | `python -m benchmarks.depth_subset --moge` and `python -m benchmarks.sfm_subset` |
| MVTec AD | `python -m benchmarks.industrial_subset` |
| Resource policies | `python -m benchmarks.scheduler --rounds 10` |
| Backends | `python -m benchmarks.inference --help` lists the explicit CPU/CUDA and output controls |
| Results and charts | `python -m benchmarks.publish_results` and `python -m benchmarks.charts` |
