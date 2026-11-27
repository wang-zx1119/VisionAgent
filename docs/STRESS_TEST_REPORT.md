# Stress and recovery tests

## Queue run

The isolated CUDA runtime received 50 mixed tasks with three concurrent clients. Four of each five task types use real vision models and the fifth reads CPU media metadata. After warm-up, 50/50 completed and artifacts passed endpoint read checks. Total wall time was 39.53 s, or 75.89 tasks per minute. P50 was 1,626.52 ms and P95 was 3,657.32 ms. Peak allocated/reserved CUDA memory was 1,756.63/2,018 MiB at a 2,600 MiB policy budget. No OOM or task failure occurred. SQLite returned `ok`. The raw evidence contains periodic allocator and process RSS samples. [Samples and tail timings](../benchmarks/results/stress.json)

A second warm-worker run processed 100 of 100 tasks in 364.17 s, with 15 s idle intervals between batches and three clients. P50/P95 were 1,697.49/3,232.88 ms. The allocator peaked at 1,759.76 MiB and reserved 2,018 MiB. There were 79 hits, 1 miss and 1 eviction, with zero OOMs and CPU fallbacks. SQLite returned `ok`. The working set peaked at 1,870.5 MiB and was trimmed by Windows in some later samples. The session overlapped isolated benchmark activity. This run covers six minutes of periodic load. Hours-scale growth, continuous long-video processing and repeated worker crashes need separate coverage. [Warm-worker run](../benchmarks/results/soak.json)

## Physical process restart

An isolated Windows worker was stopped during the depth node after the resize checkpoint had been written. Startup reconciled the task to paused. Resume reused the same resize checkpoint and completed depth and media inspection. A fresh graph executed three nodes and resume executed two. The cold restart took 8.23 s to resume and complete. The warm, fresh request including upload took 2.62 s. The timings reflect different cache states. [Restart evidence](../benchmarks/results/restart.json)

Provider authentication, insufficient balance, timeout and rate limiting are exercised with controlled test responses. The online pilot produced a real task-budget denial and the isolated video retest succeeded after adjusting its cap. The crop and video timestamp faults were injected. SQLite concurrent reads and writes were exercised by the queue run. [Provider tests](../tests/test_deepseek.py) · [Ablation](ABLATION_STUDY.md)

```powershell
.venv\Scripts\python.exe -m benchmarks.scheduler --mode stress --rounds 10 --output var/step4/stress.json
.venv\Scripts\python.exe -m benchmarks.scheduler --mode stress --rounds 20 --interval 15 --output var/step4/soak.json
.venv\Scripts\python.exe -m scripts.verify_restart --help
```
