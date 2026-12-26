# DeepRAG · 自适应多跳知识推理系统

DeepRAG 的目标是构建一个能按问题复杂度选择检索路径、跨文档累积证据、给出句级引用并在证据不足时拒答的问答系统。以 HotpotQA 为第一套基准，分别考察检索是否找全证据、答案是否正确，以及额外调用是否值得。

**Phase 1A 已有可离线复算的 BM25 检索基线。** A01–A03 已合并，A04–A06 待审核。HotpotQA 固定分片保留全部 7,405 条记录，唯一越界 ERROR 仅在准入时隔离。Smoke 20、Development 100 分别运行逐题与共享池检索。Final 500 保持封存，Reserve 6,784 未参与。当前未做生成或官方问答评分。实测结果见[进度记录](docs/PROGRESS.md)。

## 五项目标与验证路线

这是面向开放域复杂知识问答的个人 Python 工程项目。先在每题候选段落和有限共享语料中验证跨文档查询、事实比较和证据缺失场景，官方 FullWiki 留作扩展。以下均为计划。

| 目标 | 技术路线 | 需要回答的问题 |
|---|---|---|
| 多路召回与检索优化 | BM25、Milvus/BGE-M3、RRF、Cross-Encoder | 切片和 ANN 参数如何影响召回、延迟与资源？ |
| 自适应检索与多跳推理 | LangGraph、改写、子问题依赖与迭代取证 | 相同预算下，按需多跳比固定策略好在哪里？ |
| Context Engineering 与证据验证 | 句级追溯、动态 Token 分配、补检、引用校验与拒答 | 减少冗余后能否保留关键证据并减少无依据回答？ |
| Agent 工具化与工程化 | Python 工具、Function Calling、MCP、FastAPI 与 asyncio | 多轮调用能否正确选工具、受控终止且可追踪？ |
| 自动化评测与持续优化 | HotpotQA 官方评分、FlashRAG 参考、配对实验与失败归因 | 哪些组件改善了哪些样本，代价和不确定性多大？ |

## 获取与离线核对

从仓库根目录运行，使用 Python 3.12 和 uv。数据根目录必须在仓库外。以下命令在子 Shell 中移除模型凭据，退出后不改变原有环境。首次同步依赖和获取分片需要网络。

```bash
(
  unset LLM_API_KEY EMBEDDING_API_KEY RERANKER_API_KEY RAG_LLM_API_KEY
  umask 077
  export PYTHONPATH=src
  export DEEPRAG_DATA_ROOT=/workspace/deeprag-data
  export UV_CACHE_DIR=/workspace/.uv-cache-deeprag UV_SYSTEM_CERTS=true
  uv sync --locked --no-build &&
  uv run --locked --offline python -m deeprag.data fetch --root "$DEEPRAG_DATA_ROOT"
)
```

`--offline` 限制 uv 访问依赖源。数据程序仅 `fetch` 可联网，已有分片先复验，合法时直接复用。来源为 [HotpotQA](https://hotpotqa.github.io/)（Yang 等，2018，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)）的 [HF 固定版本](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/distractor)，仅获取 distractor 的 validation。完整性契约见 [DESIGN](docs/DESIGN.md)。

以下命令均可离线执行。测试默认关闭 Python 网络连接。单跑合成测试时使用 `-m 'not real'`，真实测试须传入外部数据目录。

```bash
(
  unset LLM_API_KEY EMBEDDING_API_KEY RERANKER_API_KEY RAG_LLM_API_KEY
  umask 077
  export PYTHONPATH=src DEEPRAG_DATA_ROOT=/workspace/deeprag-data
  export UV_CACHE_DIR=/workspace/.uv-cache-deeprag
  uv run --locked --offline python -m deeprag.data verify --root "$DEEPRAG_DATA_ROOT"
  uv run --locked --offline python -m deeprag.data audit --root "$DEEPRAG_DATA_ROOT"
  uv run --locked --offline python -m deeprag.data split --root "$DEEPRAG_DATA_ROOT" --seed 42
  uv run --locked --offline python -m deeprag.data split --root "$DEEPRAG_DATA_ROOT" --seed 42 \
    --policy policies/quarantine-v1.json
  uv run --locked --offline pytest tests --tb=short --data-root="$DEEPRAG_DATA_ROOT" -p no:cacheprovider
)
```

- `verify` 核对字节数、SHA-256、嵌套 schema 和实际解析行数。只接受固定分片。
- `audit` 保留严格审计语义。当前分片有一次 `SENT_ID_OUT_OF_BOUNDS`，返回 1。仅有空句警告的行保留原编号。复验记录在仓库外 `trusted/<revision>/revalidation-v2/audits/`。
- 不带政策的 `split` 仍返回 1 和 `UNRESOLVED_RECORD_ERRORS`。上述两次非零退出均为预期结果。在启用 `set -e` 的环境中应分别执行并检查退出码。
- `--policy` 指向候选 JSON。其内容必须与 `contracts.py` 独立固定的唯一授权匹配。只有快照、全量审计、事件、准入与产物全部核验通过才会发布或复用。正式种子为 42。Linux 原子不覆盖发布要求支持 `renameat2`。
- `frozen/<revision>/<任务摘要>/` 保存正式产物，重复执行会完整复算。发现缺件或冲突即拒绝，须保留现场。旧诊断数据和 `manifest-v1` 单独保留，不能作为开发输入。
- `read_visible` 需显式传入政策路径。可信构建代码先重验快照、政策及整套产物，开发接口仅返回 Smoke 或 Development 的问题或独立文档。无 Final、隔离记录或评测标签读取入口。当前验证文件与接口边界，未实现操作系统级隔离。
- 官方 JSON 与 HF Parquet 的语义对照基于人工合成样例。真实语料与检索实验仅使用固定 HF 快照。所有数据产物留在仓库外。

## 离线复现 BM25 检索

先按上文完成依赖同步和授权政策下的正式冻结。使用已验证的 Python 3.12、Linux 和 uv 环境。首次运行用新目录，已有同名结果会被拒绝。以下三步分别运行可信构建与检索、独立评分和离线复算。

```bash
(
  set -e
  unset LLM_API_KEY EMBEDDING_API_KEY RERANKER_API_KEY RAG_LLM_API_KEY
  umask 077
  export PYTHONPATH=src DEEPRAG_DATA_ROOT=/workspace/deeprag-data
  export UV_CACHE_DIR=/workspace/.uv-cache-deeprag OPENBLAS_NUM_THREADS=1
  run_id="bm25-$(date -u +%Y%m%dT%H%M%SZ)"
  for action in run score replay; do
    uv run --locked --offline python -m deeprag.experiments.retrieval "$action" \
      --root "$DEEPRAG_DATA_ROOT" --run-id "$run_id"
  done
)
```

在上述环境内，仅核验本轮结果时运行 `uv run --locked --offline python -m deeprag.experiments.retrieval replay --root "$DEEPRAG_DATA_ROOT" --run-id bm25-v1`。复算读取已保存的清单、逐题排名、候选与受限标注，逐字节比较评测输出，无须再建索引。检索使用相同分词器和固定 BM25 参数，具体口径见[设计](docs/DESIGN.md)和[评测计划](docs/EVALUATION_PLAN.md)。

每组摘要与耗时在 `runs/<run_id>/evaluation/<Smoke|Development>/<Distractor|Pooled>/metrics.json`。同目录还有逐题指标和未找全或技术失败记录。运行目录含评分专用数据，仅限可信侧访问，勿提交或对外发布。正常输出仅含状态、数量和摘要。

## 阶段与目标

| 版本 | 交付目标 | 当前状态 |
|---|---|---|
| v0.1 · Phase 1A | 数据、句级映射、BM25、检索评测、官方评分适配与 Mock | [A01–A06](docs/TASKS.md) 已完成开发，A07–A09 未执行 |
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
