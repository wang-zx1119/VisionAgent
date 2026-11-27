# Known limitations

- The on-device system is a single-host application. One coordinator admits a bounded queue and schedules parallel-ready nodes. Atomic native calls finish at safe boundaries.
- Online tests use a small predeclared public pilot. Passed graph cases validate actual artifacts and selected facts, with no broad claim across prompts, models or vendors.
- The resource-aware policy uses measured residency with heuristic headroom. Actual availability depends on the driver and other workloads.
- Lower resolution can reduce inference cost while reducing task quality. Dataset results describe a held subset. Monocular depth, point clouds and uncalibrated reconstructions retain scale limitations.
- The 60-case catalog includes scenarios without a fixed offline equivalent. The full fixed replay shows both input setup limits and quality misses. The measured six-minute warm-worker run leaves multi-hour, long-video and repeated worker-crash behavior uncharacterized.
- CUDA ORT has a measured fixed-resolution MobileNetV3 experiment. Production optimization remains explicit and model-dependent. The runtime does not require the CUDA ORT overlay.
- Linux/Docker execution depends on host support. Windows was the local validation host. Remote CI execution and maintainer license approval remain separate release gates.
