# Step 4 接入指南

- 使用 [Step 3 验收](STEP3_ACCEPTANCE.md) 与 [基准](STEP3_BENCHMARK.md) 作为本机对照。固定权重版本、输入预处理、驱动和质量档位，再重复跨设备及长时测试。
- 将真实 LLM/VLM 接入作为独立验收。用 `scripts.verify_online --run-agent` 保存 Function Calling、依赖图、核验与 Token 证据。保持本地和在线入口共用工具契约。
- 保留现有 SQLite 与 Artifact 迁移。扩展多任务并行时引入租约，并测试进程间恢复及并发写入。若增加进程级取消，应验证清理后可复用已完成节点。
- 评估 ORT CUDA、动态输入、显存测量分层和关键路径。CPU 与 CUDA 比较应保持输出等价，区分设备总用量与 PyTorch allocator 峰值。
- UI 延用 Porcelain token 和组件。通过 `/?components` 查看两种主题，新增 Viewer 时扩展工作区及键盘验收。
