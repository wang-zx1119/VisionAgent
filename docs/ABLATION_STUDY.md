# Ablation study

## Cache policy

No Cache, LRU and Resource-aware each ran the same 50-case mixed holdout. Resource-aware retained all 40 eligible warm model uses and produced lower P95 and higher throughput. LRU retained the lower median and used 7 MiB less peak allocation. Preprocessing, transfers, artifact I/O and verifier overhead remain visible in per-node samples. The policy compares measured GPU residency with the configured budget. Results will vary with model working sets and GPU occupancy. [Scheduler comparison](BENCHMARK_RESULTS.md) · [Per-node samples](../benchmarks/results/scheduler.json)

## Verifier and replan

| Variant on a deliberately invalid video timestamp | Final result |
| --- | --- |
| Fixed graph, schema validation | Failed with out-of-duration frame |
| Fixed graph, vision validation enabled | Failed with the same frame error |
| Fixed graph with validation and repair | Completed with an in-range frame |

The schema checks structure and types. The initial timestamp violated a runtime constraint. This single injected fault tests the effect of adding repair to validation. The separate online crop incident also recovered with a real DeepSeek-generated plan version. The small tests provide no population error-rate estimate. [Fixed replay](../benchmarks/results/verification.json) · [Online correction](../benchmarks/results/followup.json)

## Planner, backend, artifacts and checkpoints

The fixed graph, schema-only graph and live full Agent all passed three shared representative cases. VLM-only passed one of two eligible fact checks and did not participate in point-cloud scoring. The profile comparison showed a quality-latency tradeoff across the same eight DINO prompts. ORT CUDA numerical validation and I/O Binding results apply to one fixed FP32 export. In a follow-up the existing depth artifact eliminated a second depth invocation. In one real process interruption, checkpoint resume ran two remaining nodes while a fresh graph ran all three. The resumed elapsed time included cold startup. [Comparison and scope](BENCHMARK_RESULTS.md) · [Process restart](STRESS_TEST_REPORT.md)
