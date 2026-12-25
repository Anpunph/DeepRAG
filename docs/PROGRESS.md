# 进度与交接

**2026-12-25 UTC · Phase 0 最终修订已完成，等待人工审核。尚未进入 Phase 1A。** 依据主任务书第 1–13 章、最终补充第 14 章及本轮人工修订指令。新会话先读 [AGENTS](../AGENTS.md)，再核对本记录和 [TASKS](TASKS.md)。

## 最终修订交接

- 本轮开始时七份文档均存在。`work` 分支 HEAD 与本地 `origin/main` 均为 `d0dc0b781091bf14878e8e6b9c2fc81b8ea1bb9f`。README 已修改，其余六份未跟踪，暂存区为空。本轮沿用原稿，保留上游调研文档不变，修订其余六份。成果仅在当前工作区，尚未提交或推送到 GitHub。
- 已更新阶段授权与业务模型隔离。[DESIGN](DESIGN.md) 固化第一批范围、数据视图、审计、身份及摘要。[EVALUATION_PLAN](EVALUATION_PLAN.md) 明确重复分组、四集合分配、Final 封存、ANN 条件与单人审核规则。[TASKS](TASKS.md) 列出 A01–A03 及 T01–T20，全部 `NOT RUN`。
- 本轮只做文档与 Git 检查，没有重新调研、下载分片、读取模型密钥、调用模型、安装依赖或运行数据测试。上游目录大小、行数和摘要均为待验证预期。

## Phase 0 初稿工作记录（历史）

- Anpunph/DeepRAG，隔离分支 `work`。初稿开始时 HEAD 与远端 main 同为 `d0dc0b781091bf14878e8e6b9c2fc81b8ea1bb9f`，仅有 README，工作区、暂存区干净。补充主任务书时已有 README 和 AGENTS 的初稿修改，均保留并补全。范围为修改 README、新增 AGENTS 和 docs 五份文档，不提交、不推送。
- 核对 11 个上游固定提交与许可。读过的版本为 `all-in-rag@df20779771`、`FlashRAG@c925b7f0d4`、`hotpot@3635853403`、`beir@ef83d29307`、`ragas@8c63f10d50`、`langgraph@2d0dc8c66c`、`langchain@3e218566f2`、`python-sdk@528341bdd3`、`pymilvus@d2f6237015`、`fastapi@551b3d4a53`、`rank_bm25@47aa3ddf8d`。完整 SHA、方法和行号见[源码记录](UPSTREAM_ANALYSIS.md)。FlashRAG 的 pyproject 原始链接曾返回 503，改用同版 GitHub Contents API 读取成功。仅静态分析，未运行上游。
- 核对 HotpotQA 官方格式与评分脚本、HF 数据集元数据及实时首条验证记录的列结构。确定[句级来源与运行边界](DESIGN.md)、[四套协议、E0–E8 和 A1–A6](EVALUATION_PLAN.md)、两段独立验收及五项目标的证据要求。没有下载完整分片、安装项目依赖、启动服务、调用业务模型或执行实验。无代码能力或成绩可宣称。

## 环境证据

| 来源 | 已知事实 | 边界 |
|---|---|---|
| 历史 · 主任务书第 4 章及先前验收 | /workspace/DeepRAG，Python 3.12.14、pip 模块 26.2.2、uv 0.13.9、Git 2.56.1，4 核配额、32 GiB 上限、Swap 0、磁盘约 63 GiB/可用 60 GiB，Docker CLI 29.9.2、daemon 可达，网络 unrestricted | 独立 pip 启动脚本异常，优先 uv 或 python -m pip。FastAPI、Ragas 文档站曾 403，HotpotQA 直链曾失败，HF 元数据与数据集服务曾可达 |
| 历史 · 三次最小请求 | Kimi Coding Plan k3.1-pro 编程问答、SiliconFlow BAAI/bge-m3 的 1024 维有限向量、BAAI/bge-reranker-v2-m3 索引与排序均曾 HTTP 200 | 本轮未重测、未读取密钥。连接成功不证明业务使用许可、当前额度或正式效果 |
| 历史 · 初稿阶段只读检查 | git ls-remote、版本命令、cgroup、df、docker version、云环境状态。上述 Python、pip 模块、uv、Git、CPU 配额、内存上限与磁盘约值相符，Docker 客户端和服务端均报 29.9.2，网络策略 unrestricted | GPU 未验证，Swap 和独立 pip 未复测，未拉取镜像或部署 Milvus。不同实例需复查资源和持久化 |

## 未决事项与验证顺序

| 时点 | 尚需确认 | 处理方式 |
|---|---|---|
| 1A | 固定分片可达性、许可、完整性与真实数据是否符合契约，评分脚本依赖 | A01 核实来源及真实分片，A02 全量审计，A07 核对官方手算样例。不可达或有契约差异时报告并等待决策，不自行换源或降级 |
| 1B 前 | 用户决定合规业务服务、允许发送的数据、价格和调用上限 | 独立 RAG_LLM 配置，核实问答及自动评测授权后才做 B03。遵守 [Kimi 使用规范](https://www.kimi.com/help/kimi-code/community-guidelines)，不借用 Coding Plan。未定不阻塞 1A |
| 2 | 向量/重排费用与版本、Milvus 形态、跨实例存储 | 经批准小批对齐精确检索、测试分片恢复、镜像和重启。条件不足保留精确基线，按规模与资源决定是否延期 ANN |
| 3–5 | 固定与自适应路径是否有效，拒答和证据阈值 | 在开发集和独立挑战集验证成本、覆盖与误拒，再冻结配置。优先双人，单人记录依据和偏差，未决项单列 |
| 6–7 | 服务与工具版本、最终样本规模、批量预算及扩展实验 | 核对发行版和契约，复核 FlashRAG 排序与 CUDA 依赖。用户批准运行清单及费用后才解封 Final；P2 可推迟 |

**下一步由用户审核本轮文档并明确授权范围。** 如批准 Phase 1A 第一批，先做 A01 的最小工程、依赖锁及固定分片验证。A02、A03 按前置条件推进，A04 及之后的任务不在第一批范围。当前停止等待审核。
