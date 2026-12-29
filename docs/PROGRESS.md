# 当前进度

Phase 0–2 已完成并合并。Phase 3 的计划与桥接（[PR #13](https://github.com/Anpunph/DeepRAG/pull/13)）、固定两跳与离线复算（[PR #14](https://github.com/Anpunph/DeepRAG/pull/14)，`7ace68d`）均已合并。P3-06～07 已完成[配对入口与评分](../tests/phase3/test_experiment.py)的合成验证。此前 10 项相关测试通过，含本地官方脚本、失败分母、断点续跑及未知用量冻结。本轮配对入口相关测试 6 项通过。Final 保持封存。

- **资产**　复用固定快照、manifest-v2 与 bm25-v1。已校验两份分词器并重建 Smoke、Development 文档向量与 FLAT 索引。未沿用旧向量空间。
- **真实 Smoke 已完成**　[双协议自然运行](RESULTS.md#phase-3-真实-smoke)共 80 个回答，含复用 2 个。E5 40 次均只执行原问检索，规划严格通过与实际两跳均为 0/40。33 次计划失败，7 次查询保护停止。没有可归因于多跳的收益证据。
- **异常**　首题 Schema 400 已结算，保留 MISSING_RELATION。Distractor 第 12 题重排 429 用量未知，原请求冻结未重发，复用同条件重排结果后独立回答。旧任务表的首题冻结状态已过时。
- **下一步**　等待分析规划与约束失败。P3-06～07 及 Phase 3 尚未验收，未执行 Development、等预算或消融。
