# DeepRAG · 自适应多跳知识推理系统

DeepRAG 的目标是构建一个能按问题复杂度选择检索路径、跨文档累积证据、给出句级引用并在证据不足时拒答的问答系统。以 HotpotQA 为第一套基准，分别考察检索是否找全证据、答案是否正确，以及额外调用是否值得。

**Phase 0 最终修订已完成，等待人工审核。Phase 1A 尚未开始。** 仓库尚无可执行程序、依赖清单、数据、索引、测试套件或实验成绩。历史云环境曾完成三个接口的连通性检查，详情见[进度记录](docs/PROGRESS.md)。这些检查不能证明业务模型使用已获授权。

## 五项目标与验证路线

这是面向开放域复杂知识问答的个人 Python 工程项目。先在每题候选段落和有限共享语料中验证跨文档查询、事实比较和证据缺失场景，官方 FullWiki 留作扩展。以下均为计划。

| 目标 | 技术路线 | 需要回答的问题 |
|---|---|---|
| 多路召回与检索优化 | BM25、Milvus/BGE-M3、RRF、Cross-Encoder | 切片和 ANN 参数如何影响召回、延迟与资源？ |
| 自适应检索与多跳推理 | LangGraph、改写、子问题依赖与迭代取证 | 相同预算下，按需多跳比固定策略好在哪里？ |
| Context Engineering 与证据验证 | 句级追溯、动态 Token 分配、补检、引用校验与拒答 | 减少冗余后能否保留关键证据并减少无依据回答？ |
| Agent 工具化与工程化 | Python 工具、Function Calling、MCP、FastAPI 与 asyncio | 多轮调用能否正确选工具、受控终止且可追踪？ |
| 自动化评测与持续优化 | HotpotQA 官方评分、FlashRAG 参考、配对实验与失败归因 | 哪些组件改善了哪些样本，代价和不确定性多大？ |

## 现在可以做什么

在仓库根目录可离线核对工作区与设计，阅读文档无需安装依赖或配置密钥。

```bash
git status --short --untracked-files=all
git rev-parse HEAD
cat AGENTS.md docs/PROGRESS.md
```

本阶段没有服务启动、数据下载或评测命令。[第一批开发契约与 T01–T20](docs/TASKS.md)已写入文档，全部尚未执行。获授权后，A01–A03 将只处理固定分片、数据审计与确定性划分，模型调用预算为零。真实生成须另行批准模型用途与预算。

| 版本 | 交付目标 | 当前状态 |
|---|---|---|
| v0.1 · Phase 1A | 数据、句级映射、BM25、检索评测、官方评分适配与 Mock | 未开始，可独立验收 |
| v0.1 · Phase 1B | 真实模型生成答案与证据，记录质量、费用和延迟 | 待 1A 及业务模型授权 |
| v0.2 · Phase 2 | Dense、RRF、重排与检索对照 | 规划 |
| v0.3 · Phase 3–4 | 改写、分解、固定与自适应多跳 | 规划 |
| v0.4 · Phase 5 | 证据充分性、补检、引用验证和拒答 | 规划 |
| v1.0 · Phase 6–7 | API 与工具接入、可靠性、实验及案例交付 | 规划 |

仅完成 1A 时可展示检索和基础评测工程，不宣称已完成真实 Baseline RAG。

## 阅读入口

| 需要了解 | 文档 |
|---|---|
| 开发边界、安全和会话交接 | [AGENTS.md](AGENTS.md) |
| 当前基线、限制与待确认事项 | [PROGRESS.md](docs/PROGRESS.md) |
| 阶段依赖、第一项任务和验收条件 | [TASKS.md](docs/TASKS.md) |
| 上游源码证据和复用边界 | [UPSTREAM_ANALYSIS.md](docs/UPSTREAM_ANALYSIS.md) |
| 接口、证据流、状态机及持久化 | [DESIGN.md](docs/DESIGN.md) |
| 语料、指标、对照、消融及预算 | [EVALUATION_PLAN.md](docs/EVALUATION_PLAN.md) |
