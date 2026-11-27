# Project technical guide

Trace an image task from `apps/web/src/studio.tsx` through `apps/api/main.py`, then `runtime.py` and `graph_engine.py`. The planner supplies a typed DAG. The graph validator resolves JSON artifact references, detects cycles and checks each tool's declared contract. CPU work can overlap a GPU lane. SQLite and the artifact store persist node outcomes and associated digests. Recovery preserves successful branches and re-verifies their outputs.

VisionAgent owns the registry, graph executor, verifier, scheduler, checkpoints, Studio and evaluation harness. Grounding DINO and SAM 2.1 supply open-label boxes and prompt-conditioned masks. ByteTrack maintains identity across frame detections. Depth Anything produces relative inverse depth. MoGe estimates point maps and camera parameters. Open3D provides geometry operations and PyCOLMAP supplies incremental structure from motion. ONNX Runtime executes exported models. Calibration sets the units each pipeline can support.

## Interview discussions

- **How can model planning stay bounded?** The registry fixes the allowed tools. A typed dependency graph validates attachment scope and coordinates before enqueue, and budgets cap online requests.
- **How should a CUDA cache choose an eviction?** LRU is a strong baseline. This project separates resident tensor bytes, estimated working space and allocator reservation, then compares reload churn against end-to-end latency and capacity.
- **Why profile CUDA and CPU separately?** A short model launch can hide synchronization and transfers. Kernel evidence and matched end-to-end scopes answer different questions.
- **What is a correct depth claim?** The input model emits relative depth. Middlebury provides calibration and a separate alignment subset, so the reported accuracy applies to aligned predictions.
- **How is restoration verified?** The checkpoint binds input/output SHA-256 and execution settings. Killing the test API at an atomic boundary exercises real process restoration.

## Résumé wording

Built a local visual-agent workspace with typed execution graphs, verified artifacts and restartable workflows. Integrated real DeepSeek tool calling and video semantics with a bounded usage ledger. Evaluated GPU cache policies, COCO detection subsets and CPU/CUDA inference using reproducible baselines. Consult the published sample counts and performance tables before quoting numbers. [Measured evidence](BENCHMARK_RESULTS.md)

## Code walkthrough

| Layer | Entry points and concepts |
| --- | --- |
| Plan and execute | `plans.py` validates references and relationships; `graph_engine.py` identifies runnable nodes and binds typed artifact IDs; `runtime.py` handles sessions and task events |
| Protocol and billing | `providers.py` accumulates streaming tool arguments by index, returns named tool results by call ID and scopes reasoning replay to DeepSeek. `api_ledger.py` reserves cost before dispatch and records actual usage |
| Artifact and recovery | `storage.py` persists metadata and digests in SQLite and bytes separately. `checkpoints.py` verifies durable outputs when deciding which nodes remain complete |
| Models and concurrency | `catalog.py` names pinned weights and licenses. `local_models.py` protects leased models, estimates headroom and records load costs. CUDA allocation failures trigger eviction or an allowed device fallback |
| Vision | `vision2d.py` handles detection / mask / count adapters. `video.py` maps frames into detector and ByteTrack calls. `spatial.py` applies relative depth, Open3D and PyCOLMAP |
| Evaluation | `benchmarks/runner.py` scores task results and facts. Dedicated runners measure labeled visual subsets and scheduler traces. `publish_results.py` builds the checked viewer index |

On the shared GPU workload, LRU leads at P50 while the resource-aware policy leads at P95 and throughput. Use those differences to discuss workload and memory assumptions. The verifier checks schema and artifacts first, then uses semantic review where the plan and permissions support it. A controlled bad crop exercises a replanned branch. A true API stop during depth computation exercises restart behavior independently of replanning. The methods are covered by [Ablations](ABLATION_STUDY.md) and [Recovery](STRESS_TEST_REPORT.md).
