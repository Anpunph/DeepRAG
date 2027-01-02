# DeepRAG · 自适应多跳知识推理系统

DeepRAG 的目标是构建一个能按问题复杂度选择检索路径、跨文档累积证据、给出句级引用并在证据不足时拒答的问答系统。以 HotpotQA 为第一套基准，分别考察检索是否找全证据、答案是否正确，以及额外调用是否值得。

**Phase 1A 支持离线检索、确定性 Mock 和官方脚本复算。** A01–A09 已合并。Phase 1B 已合并，使用 Qwen3.8-Flash 完成 B03 单题及 B04–B05 双协议真实问答、官方评分和断网复算。Phase 1B 真实批次限冻结 Smoke 20 题，每题按两个协议各生成一次，默认仍离线。HotpotQA 固定分片保留全部 7,405 条记录，唯一越界 ERROR 仅在准入时隔离。逐题与共享池检索已覆盖 Smoke 20 和 Development 100，Phase 1A Mock 链路仅验证 Smoke。Final 500 保持封存，Reserve 6,784 未参与。实测结果见[历史结果](docs/RESULTS.md)。

## Phase 5 证据反馈

[E7](docs/DESIGN.md#p5-05-e7-实验接入) 沿用 E6-v2 路由和装箱，生成前判断与生成后验答共用一次补检，仍缺证或冲突时主动拒答。[Development 正式配对](docs/RESULTS.md#p5-05-e7-development-正式配对)中 E7 技术失败 366/400 题次，四批 Joint F1 均低于 E6-v2。批量入口支持双协议配对、封存和复算。[两轮同样本评审](docs/RESULTS.md#p5-05-e7-第二轮评审复验)有效判断从 7/20 增至 12/20，[第三轮](docs/E6_PAIR.md#5-e7-小样本评审复验)待验证。

## Phase 4 自适应检索

[E6](src/deeprag/multihop/adaptive.py) 复用原有规划器，通过 LangGraph 条件边决定是否继续第二跳。HotpotQA 检索 1–2 轮。独立 Mixed 仅在明确的大写转换请求上走本地 Direct。见[合成轨迹与限制](docs/RESULTS.md#phase-4-e6-离线验收)及[真实实验计划](docs/EVALUATION_PLAN.md#phase-4-三臂配对)。

[E6-v2](docs/DESIGN.md#e6-v2-自适应路由) 沿用同一张图。高置信度单实体查询跳过规划，仍用原问检索。多跳按实际可见正文判断是否提前停止，桥接失败可回退原问。`comparison="e6_v2"` 仅供模拟单臂，`"e6_v2_natural"` 和 Development 的 `"e6_v2_equal"` 按题交替 E6、E6-v2，分别配置两臂预算。见[离线结果](docs/RESULTS.md#e6-v2-离线回放)与[配对方案](docs/EVALUATION_PLAN.md#e6-v2-自适应配对)。

[四批实验命令](docs/E6_PAIR.md)使用已有 Lite 库和原配对入口，按 Development 两协议、两档预算运行并汇总。[独立 Mixed](docs/MIXED.md) 支持 E4/E5/E6 三臂和 E6/E6-v2 双臂的 Mock 与真实评测，复用冻结语料建库，封存后单独评分。

沿用 [experiment 入口](src/deeprag/multihop/experiment.py)。`comparison="e6"` 单独运行模拟 E6，`"adaptive_natural"` 轮换运行 E4/E5/E6，Development 另支持 `"adaptive_equal"`。显式传入 `mock=httpx.MockTransport(handler)` 和覆盖各臂的 Budget。构造示例见[测试](tests/phase4/test_adaptive.py)。样本 result 中的 route、route_reason、progress、traces、completed、stop 分别记录首选路线、原因、进展、实际查询与榜单、轮数和停止原因。HotpotQA 三臂的 evaluate 报告保留 E5−E4，新增 e6_minus_e4 与 e6_minus_e5。Mixed 的真实入口见 [mixed_live](src/deeprag/experiments/mixed_live.py)。

固定两跳专项对照也使用该入口。`comparison="e5_v2_natural"` 配对原 E5 与 E5-v2，Development 另支持 `"e5_v2_equal"`。两臂分别分配同额预算，`evaluate` 的 `paired` 差值为 v2−E5。仅第二跳回退原问时改变合榜，见[离线对照](docs/RESULTS.md#e5-v2-原问回退融合)。

独立 Mixed 的[合成集](src/deeprag/data/mixed.py)和[路由评分](src/deeprag/evaluation/routing.py)可在 Windows 离线验证。已有 Python 3.12 开发环境中执行 `python -m pytest -q -p no:cacheprovider tests/phase4/test_routing.py tests/phase4/test_mixed_prep.py`。在可信端调用 `inputs, references = mixed.synthetic()`，仅将 `inputs` 交给推理端。Linux 端用其构造 Mixed 试次，完成 Mock 实验后先调用 `bundle.verify()`，再用 `routing.evaluate(bundle.data, references)` [单列评分](docs/EVALUATION_PLAN.md#5-两套独立挑战集与可靠性)。可信端去重、人工盲审、冻结与结果回读见 [Mixed 交接步骤](docs/MIXED.md)。

Mixed 模拟支持 `e6_v2` 单臂与 `e6_v2_natural` 配对，使用同一路由评分入口。以下为无凭据的 Linux 集成用例。HotpotQA 评分用例只需仓库外已核验的官方脚本，省略数据目录参数则跳过这些用例。

```bash
uv sync --locked --group dev
uv run --locked --offline python -m pytest -q tests/phase4 --data-root=/workspace/deeprag-data
```

## Phase 3 固定两跳设计

**P3-01～05 支持离线固定两跳。** [查询规划](src/deeprag/query/)生成计划并核对桥接来源，[多跳运行器](src/deeprag/multihop/)使用受控向量和显式 HTTPX 假传输执行单轮 E4 或两轮 E5。运行器复用 BM25、Dense、RRF、整池重排、原句装箱及官方评分接口。[双协议 Development 已验收](docs/RESULTS.md#phase-3-development-正式配对)。

在已有锁定环境中运行[合成用例](tests/phase3/test_planning.py)，无需凭据或数据目录。

```bash
python -m pytest -q -p no:cacheprovider tests/phase3/test_planning.py
```

[第二批用例](tests/phase3/test_multihop.py)中的本地集成项需要已校验的两个分词器及官方评分脚本。它只读指定文件，使用临时合成 Milvus Lite 集合，不加载历史索引。请在无凭据的锁定环境执行。

```bash
python -m pytest -q -p no:cacheprovider tests/phase3/test_multihop.py --data-root /workspace/deeprag-data
```

[独立配置](configs/multihop.yaml)只开放 mock。见测试中的 `example`、`approve` 和 `test_local_lite_official_and_disconnected_replay`。通过 `Batch.approve` 绑定同批全部输入与模拟预算，调用 `await run(batch, trial, resources, transport)`。中断后以相同参数调用 `resume`。`collect(batch, trials)` 检查全批已封存，按准入顺序返回，缺题时阻断发布。可信端用 `score(bundle, reference, scorer)` 独立评分，用 `Bundle.save` 导出至仓库外，另存校验摘要。`replay(Bundle.load(path, trusted_checksum))` 从封存内容重算，支持未评分和已评分产物。传入 `with_usage=True` 时，`historical_work` 返回原运行用量，`replay_work` 仅统计离线回放新增用量。

调用时用 `Planner(httpx.MockTransport(handler))` 注入模拟回复。把 `await planner.plan(question)` 放入只读 `QueryContext(plan, scope, strategy)`，以 `next_query(1, None, ctx)` 取得首问。Bridge 用 `make_window(ctx, hits)` 装入外部提供的可见块，再调用 `await planner.bind(plan, window)`。第二步用新上下文记录已访问的首问和对应窗口，调用 `next_query(2, binding, ctx2)`。独立步骤无需窗口，binding 传 None。先查 `stop_reason`，有终止原因时不得继续。

见[执行与回退](docs/DESIGN.md#phase-3-固定两跳)、[配对与消融](docs/EVALUATION_PLAN.md#phase-3-配对设计)、[容量估算](docs/EVALUATION_PLAN.md#phase-3-容量规划)和[剩余任务](docs/TASKS.md#phase-3-固定多跳与问题分解)。

### P3-06～07 配对入口

[experiment](src/deeprag/multihop/experiment.py) 提供 Python 异步入口，按划分、协议和预算档分别运行。默认不联网。Smoke 跑 natural，Development 跑 natural 和 equal，均分 Distractor 与 Pooled。Development Pooled 的自然组同时用同一份 E5 计划进行 raw 检索，重新取证与填槽，不生成消融答案。测试中的[合成示例](tests/phase3/test_experiment.py)使用假传输和仓库外官方脚本。

```bash
python -m pytest -q tests/phase3/test_experiment.py --data-root=/workspace/deeprag-data
```

```python
from deeprag.multihop.experiment import experiment
from deeprag.evaluation.multihop import evaluate

# cases 按冻结 ID 顺序提供每题的 (Trial, Resources)，由入口派生各臂。
bundle = await experiment(run_id, cases, ids, "natural", budget, mock=fake_transport)
# 仅可信评分端持有同序参考记录和官方脚本目录
report = evaluate(bundle, references, scorer_dir)
```

- 可信构建端用 `frozen_inputs(split, protocol)` 读取问题与可见块。HotpotQA 使用固定 bm25-v1，Mixed 使用冻结的 `visible.json`。按 `scope_for` 绑定作用域。真实输入需已确认的 `live_profile(编码版本, 重排版本)`、以该 profile.space 构造的 DenseIndex、只读 Lite 和 `Resources.pinned` 的两个固定分词器。先在无密钥环境启动并核验本地库，再由可信运行环境向调用端注入各自凭据。
- 下一批真实实验待单独授权。先以相同参数和 deployment 运行 `preflight`，按返回的 binding 核准数据、派生文本、服务版本、免费权益与止付、调用及 Token 上限和期限。Budget 的 nominal 按 10⁻¹⁰ 元计，去改写计入自然 E5 组总额。获批后以 deployment、approved_binding 和 data_and_free_limits_confirmed=True 代替 mock。不同批次预先分配互不透支的额度。
- 同一 run_id 和参数续跑，沿用原账本目录中的 `p306-<run_id>`，未知派发停发核账。结果按题保存。用 Bundle.save 存至仓库外并保留 checksum，离线 Bundle.load 后可重复评分。references 为同序的 sample_id、original_id 和 gold（answer、supporting_facts）。报告含官方输出、配对区间、证据损失、服务用量和单题耗时。Mock 用量只反映模拟，语义支持需另有审核依据。

## Phase 2 独立检索与复算

固定 Smoke 和 Development 的双协议检索。E1 为 BM25，E2 为 BGE-M3 + Milvus Lite FLAT/COSINE。E3 复用两路前 50 名做 RRF，E4 用非 Pro BGE Reranker 对同一完整融合池打分。见[检索结果](docs/RESULTS.md#phase-2-双协议检索)、[设计](docs/DESIGN.md#33-融合重排和回放)及[评测计划](docs/EVALUATION_PLAN.md#phase-2-检索对照)。

在锁定的 Python 3.12 环境和原仓库外目录下，以下命令无需凭据，不启动 Milvus 或调用模型。请分别在对应版本使用。当前分支使用[第三批配置](configs/diagnostics.yaml)，从同版上游原始全榜、封存父池和重排结果离线核对证据流、词项、装箱预算与深度实验。

```bash
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run --locked --offline python -m deeprag.experiments.diagnostics replay
```

- 第三批已发布到仓库外 `/workspace/deeprag-data/runs/p206-diagnostics-v1/`。同一入口的 `score` 只在目标不存在时首次发布，已有结果用 `replay` 逐字节比对。汇总看 `metrics.json`，各组 `paired.jsonl`、`packing.jsonl` 仅供可信离线审核。禁止把诊断标签和预算反推结果传回检索或装箱。
- 独立核对第二批时在 `f46fc3b6f6ec291a9f93371ef6f2df18a1d5e691` 版本运行 `uv run --locked --offline python -m deeprag.experiments.hybrid_score replay`。只确认缓存时用同一版本的 `hybrid_score cache`。
- [第二批配置](configs/hybrid.yaml)只作用于本批。仓库外 `/workspace/deeprag-data/runs/p204-smoke-development-v1/` 的 `parents` 保存封存两路输入、贡献及有序父池，`sealed` 保存派发、用量、全池分和位次变化，`evaluation` 保存配对指标和装箱映射。`hybrid_run plan --tokenizer <固定分词器路径>` 与授权在线派发绑定原生产版本。`hybrid_score score` 仅在尚未发布时独立评分，已有结果用 `replay`。禁止重启已封存在线任务。
- 独立核验第一批须在 `872e5870179c124377487bccaef344e0eaa31758` 检出中使用 `uv run --locked --offline python -m deeprag.experiments.dense_eval replay`。需要核对向量时才使用该版的 `dense_eval cache`。
- [独立配置](configs/dense.yaml)与 Phase 1 的 BM25、装箱及身份规则并存。仓库外 `/workspace/deeprag-data/runs/p201-smoke-development-v1/` 保存计划、账本、向量、库、封榜及评测，参照 `bm25-v1/`。缺失或版本不符时停止。仅 `cache` 读取并检查已封存的向量分片，`replay` 从同版全榜、调用收据和参考数据复算。
- 已执行流程为 `deeprag.experiments.vectorize plan --tokenizer <本地固定分词器>`、经单独审批的在线向量化、`deeprag.experiments.dense_eval run` 和 `score`。前两步绑定原始开发版本和账户核验，后两步分别发布新榜和评分，禁止覆盖已封存成果。不得删除账本、重新发起本批或复用原授权。检索进程不注入任何模型密钥。
- `retrieval_only` 排除生成。新语料、新授权域、向量缺失或模型漂移都需要重新核准。第三批合成专项测试用 `uv run --locked --offline pytest -q -p no:cacheprovider tests/phase2/test_diagnostics.py`。历史证据见[离线诊断](docs/RESULTS.md#性能与证据)。

## Phase 1B 配置与离线验收

- [models.yaml](configs/models.yaml) 管理服务、推理、速率与价格。[retrieval.yaml](configs/retrieval.yaml) 管理切片、BM25、装箱。[experiment.yaml](configs/experiment.yaml) 管理运行、评测、输出和预算。启动时统一加载，无热更新。改 YAML 不授予调用、数据或 Final 权限。
- 默认 Smoke、Pooled Context、Mock、零预算。A09 新建时仅 `--mode`、`--protocol` 可覆盖对应 YAML 项，Mock 仍须 `--source` 指向本版封存的检索运行。后续操作按原清单校验。跨代码版本请用对应检出和依赖锁复算。
- 离线运行无需密钥文件。[.env.example](.env.example) 仅列名称。仅获授权时，业务密钥 `RAG_LLM_API_KEY` 从被忽略的 `.env.local` 或同名环境变量按需读取，本地文件优先。禁止借用 Coding Plan。Embedding 和 Reranker 各有独立的 Phase 2 入口，历史授权不延续至新实验。
- 使用下节的锁定环境后，可单独检查公开配置、摘要与合成验收。B02 默认关闭思考，并发上限 10。性能对照仅用同一组合成输入和 100 毫秒固定延迟，输出目录必须是仓库外的新目录。B02 没有线上 CLI。北京地域免费试用须在后续授权前核实用尽即停，禁止 Batch 和自动付费。计费依据、重试和待审批事项见[业务模型核查](docs/BUSINESS_LLM.md)。

```bash
(
  unset LLM_API_KEY EMBEDDING_API_KEY RERANKER_API_KEY RAG_LLM_API_KEY
  export PYTHONPATH=src UV_CACHE_DIR=/workspace/.uv-cache-deeprag
  uv run --locked --offline python -m deeprag.config
  uv run --locked --offline pytest tests/test_config.py tests/test_qwen.py tests/test_concurrent.py -m 'not real' -p no:cacheprovider -q
  uv run --locked --offline python -m deeprag.experiments.simulate --output "/workspace/deeprag-data/acceptance/qwen-$(date -u +%Y%m%dT%H%M%SZ)"
)
```

### B03 单题验证与回放

数据目录为 `/workspace/deeprag-data`。B04 源码摘要已变化，请在独立检出中使用 B03 合并版 `7ddf9b439e0bed7730b892fe83d9899556c19f1a` 及其锁定环境。以下离线命令不读密钥、不联网。首次预检核对冻结 Smoke 首题、Distractor BM25 Top-10 和完整请求上界。正常提交或合并后须保留可追溯到获批基准的 Git 历史，并通过[版本兼容性核验](docs/BUSINESS_LLM.md#b03-单题准入与恢复)。回放只读已封存的排名、预测与账本，重新执行官方评分和独立诊断，不补写产物。

```bash
PYTHONPATH=src .venv/bin/python -m deeprag.experiments.online_smoke check
PYTHONPATH=src .venv/bin/python -m deeprag.experiments.online_smoke replay
```

显式 `online` 入口仅限[已批准的单题权限](docs/BUSINESS_LLM.md#b03-单题准入与恢复)，调用前需用 `--confirmed-free-tokens` 声明已核实的可用额度下限，并逐项确认 `--stop-enabled`、`--usage-and-data-authorized`、`--credential-confirmed`。本次首题已完成，复核使用 `replay`。禁止删除账本、重置预算、换题或将单题权限用于 B04。

### B04–B05 双协议 Smoke

在仓库根目录使用锁定环境。预检不联网、不读密钥。它复核两套 A09 检索结果及冻结 Smoke，逐题重建装箱和输入上界。输出的 `plan` 绑定源码、配置和全部 40 题次。

```bash
PYTHONPATH=src .venv/bin/python -m deeprag.experiments.batch dry-run
```

仅在[批量准入条件](docs/BUSINESS_LLM.md#b04-双协议准入)全部满足时，使用同一模块的 `online --plan <预检摘要> --confirmed-free-tokens <已核实余额下限> --stop-enabled --usage-and-data-authorized --credential-confirmed`。仅首次启动使用 online。恢复用 `resume` 和相同参数，禁止另起目录或清空账本。未知用量须先核账。

本批次已完成。后续源码变化时，须用独立检出的 PR #7 合并版 `9b409278ec5d18415e9d96ce264d96d2d0a77a0a` 及对应依赖锁。复核只需使用下方的 `replay`，无需重新生成或写入评分。以下命令均不调用模型。产物位于仓库外 `runs/b04-e1-smoke-paired-v1/`。中断批次按固定分母报告缺失，不计作完成基线。

```bash
export PYTHONPATH=src
.venv/bin/python -m deeprag.experiments.batch status
.venv/bin/python -m deeprag.experiments.batch score
.venv/bin/python -m deeprag.experiments.batch replay
```

技术路线与后续交付见[阶段与目标](#阶段与目标)及[任务表](docs/TASKS.md)。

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

以下命令均可离线执行。测试默认关闭 Python 网络连接。单跑合成测试时使用 `-m 'not real'`，真实测试须传入外部数据目录，完整回归的额外输入见下文「离线复现 Smoke 评测」。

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

## 离线复现 Smoke 评测

使用上文的正式冻结目录。A07 需要在仓库外准备原版脚本和同提交的 Apache-2.0 许可证，已有文件直接复验。仅首次获取需要网络。在隔离环境执行前，按[上游记录](docs/UPSTREAM_ANALYSIS.md)审读脚本，核实依赖、读取的两个 JSON 和输出行为。

```bash
(
  set -euo pipefail
  unset LLM_API_KEY EMBEDDING_API_KEY RERANKER_API_KEY RAG_LLM_API_KEY
  umask 077
  upstream=/workspace/deeprag-data/upstream/hotpot
  commit=3635853403a8735609ee997664e1528f4480762a
  mkdir -p "$upstream"
  cd "$upstream"
  for file in hotpot_evaluate_v1.py LICENSE.txt; do
    if [ ! -e "$file" ]; then
      curl -q --proto '=https' --fail --silent --show-error --max-time 30 --max-filesize 40000 \
        "https://raw.githubusercontent.com/hotpotqa/hotpot/$commit/$file" -o "$file" \
        -w '%{http_code}\n' | grep -x 200
    fi
  done
  sha256sum --check <<'SUMS'
d35fc91a6db21d791dbdda11daf3856e9359f5701d54e3eefba20d88fecc02c0  hotpot_evaluate_v1.py
9c264489d021e5905c0544f75e292c63f78dca56acd2aec395dd36dcc41940c7  LICENSE.txt
SUMS
)
```

每个协议先独立检索并封存，再用显式的 `--source` 关联 Mock。以下在第 7 个终态后暂停，省去 `--limit 7` 即可连续执行。中断后沿用打印的 ID 执行 `status` 和 `resume`，新实验请用新 ID。重复 `new` 会拒绝覆盖。

```bash
(
  set -euo pipefail
  unset LLM_API_KEY EMBEDDING_API_KEY RERANKER_API_KEY RAG_LLM_API_KEY
  umask 077
  export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 UV_CACHE_DIR=/workspace/.uv-cache-deeprag
  root=/workspace/deeprag-data
  smoke_experiment() {
    uv run --locked --offline python -m deeprag.experiments.phase1a "$@" --root "$root"
  }
  batch="smoke-$(date -u +%Y%m%dT%H%M%SZ)"
  for protocol in Distractor Pooled; do
    for mode in retrieval_only mock; do
      id="$batch-$protocol-$mode"
      echo "$id"
      args=(--run-id "$id" --mode "$mode" --protocol "$protocol")
      if [ "$mode" = mock ]; then args+=(--source "$batch-$protocol-retrieval_only"); fi
      smoke_experiment new "${args[@]}" --limit 7
      for step in status resume score replay; do
        smoke_experiment "$step" --run-id "$id"
      done
    done
  done
)
```

- `status` 显示状态、尝试和失败原因计数。未确认的执行结果会阻断续跑，保留现场核查。仅明确的离线 Mock 超时可重试一次。配置、版本、摘要或来源冲突时禁止复用。
- `score` 从封存输出独立评分，`replay` 只读复算并逐字节核对。两者均不发起检索或生成。Mock 固定取前 10 块，用 1,200 个 Unicode 码点装箱。仅用于验证接口，禁止作为真实问答成绩。
- `runs/<run_id>/` 含清单、受限输入、检查点、`output/` 事件与预测、`evaluation/` 评分及诊断。检索与装箱证据见[历史结果](docs/RESULTS.md#smoke-装箱与-mock)。运行器只支持正式 Smoke，原始 ID、题目和标签不得对外展示。
- 全量测试需原始分片、正式冻结、已审评分脚本和 `runs/bm25-v1/` 的 A06 基线。该历史基线供逐字节回归对照，运行 A09 本身无需此目录。若从空目录重建，先按上节使用 `run_id=bm25-v1` 完成 A06 三步，已有证据不覆盖。

在上述离线环境中，使用下列命令运行完整回归。

```bash
(
  unset LLM_API_KEY EMBEDDING_API_KEY RERANKER_API_KEY RAG_LLM_API_KEY
  umask 077
  export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 UV_CACHE_DIR=/workspace/.uv-cache-deeprag
  uv run --locked --offline pytest tests --data-root=/workspace/deeprag-data --tb=no -p no:cacheprovider
)
```

## 阶段与目标

| 版本 | 交付目标 | 当前状态 |
|---|---|---|
| v0.1 · Phase 1A | 数据、句级映射、BM25、检索评测、官方评分适配与 Mock | [A01–A09](docs/TASKS.md) 离线验收通过并已合并 |
| v0.1 · Phase 1B | 真实模型生成答案与证据，记录质量、费用和延迟 | [PR #7](https://github.com/Anpunph/DeepRAG/pull/7) 已合并，[双协议 Smoke 验收通过](docs/RESULTS.md#phase-1b-真实问答) |
| v0.2 · Phase 2 | Dense、RRF、重排与检索对照 | [第三批诊断与对照](docs/RESULTS.md#证据流与排名)必选项已验收并合并 |
| v0.3 · Phase 3–4 | 改写、分解、固定两跳与 [LangGraph StateGraph 自适应检索](docs/DESIGN.md#自适应检索与反馈) | Phase 3 已验收，[E6](#phase-4-自适应检索) 已通过离线验收，三臂对照已完成，E6-v2 已完成 [Development 真实配对](docs/RESULTS.md#e6-v2-development-真实配对)和 [Mixed 路由评测](docs/RESULTS.md#mixed-v1-正式路由评测) |
| v0.4 · Phase 5 | 证据充分性、补检、引用验证和拒答 | 已归档 E7 正式配对与两轮评审结果，待第三轮复验 |
| v1.0 · Phase 6–7 | [FastAPI、Function Calling、MCP、asyncio 与 Docker 演示](docs/DESIGN.md#6-服务与故障边界)，核心实验交付 | 规划 |

仅完成 1A 时可展示检索和基础评测工程，不宣称已完成真实 Baseline RAG。

## 阅读入口

| 需要了解 | 文档 |
|---|---|
| 开发边界、安全和会话交接 | [AGENTS.md](AGENTS.md) |
| 当前进度与阻塞 | [PROGRESS.md](docs/PROGRESS.md) |
| 历史指标、限制与证据 | [RESULTS.md](docs/RESULTS.md) |
| 阶段依赖、第一项任务和验收条件 | [TASKS.md](docs/TASKS.md) |
| 上游源码证据和复用边界 | [UPSTREAM_ANALYSIS.md](docs/UPSTREAM_ANALYSIS.md) |
| 接口、证据流、状态机及持久化 | [DESIGN.md](docs/DESIGN.md) |
| 语料、指标、对照、消融及预算 | [EVALUATION_PLAN.md](docs/EVALUATION_PLAN.md) |
