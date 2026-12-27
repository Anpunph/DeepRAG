# 进度与交接

**Phase 1A、Phase 1B 均已验收并合并。** [PR #7](https://github.com/Anpunph/DeepRAG/pull/7) 于 2026-12-27 合并到 `main`，获批基准为 `9b409278ec5d18415e9d96ce264d96d2d0a77a0a`。此前各批状态按交付时点保留。

## Phase 2 检索专项设计 · 2026-12-27

分支 `docs/phase2-retrieval-design`，仅更新文档。设计方向已确认，[接口与权限](DESIGN.md#31-phase-2-检索边界)、[检索对照](EVALUATION_PLAN.md#phase-2-检索对照)和[三批任务](TASKS.md#phase-2-多路召回与检索优化)已完成一致性审核，开发待授权。未安装依赖、启动 Milvus、调用模型或执行实验。下列实验数据均复用历史结果。

- [Development 100 题](#真实检索指标)用于选参。Distractor、Pooled 的 CER@3/5/10 分别为 47% / 63% / 86% 和 39% / 51% / 74%。[遗漏分析](#development-失败分析)中，Top-10 未找全 14/26 题，漏 15/29 块，中位排名 14/19。共享池 999 篇、1,687 块，29 个漏块均有词项交集，需区分弱匹配、竞争排名和多跳缺口，不能排除语义差异。
- 下方 B04–B05 的 40 题次中，35 次检索已找全，15 次装箱后不再完整。Phase 2 固定装箱，以排序和候选覆盖的配对变化解释保留损失，避免用 Smoke 调参。Final 继续封存。
- 首个未实施任务为 P2-01。第一批需另批开发、依赖与本地向量库运行。公开请求定义确认 Embedding 文本数组上限为 32 条，重排批量 16 仅为配置建议。真实向量化前按[服务核查](DESIGN.md#34-siliconflow-服务核查)确认账户、数据外发范围、长度限制、调用和费用上限，授权不足时限于获批离线工作。

## Phase 1 历史交付

[PR #4](https://github.com/Anpunph/DeepRAG/pull/4) 合并至 `main` 的获批提交为 `31f8b8f63b96c022e538d2b519322e935aa1ea47`。以下 Phase 1A 实测为各批交付时的历史记录。

## B04–B05 双协议 Smoke · 2026-12-27

[PR #6](https://github.com/Anpunph/DeepRAG/pull/6) 已合并。分支 `feat/phase1b-batch-evaluation` 基准为 `7ddf9b439e0bed7730b892fe83d9899556c19f1a`。**B04、B05 及 Phase 1B 双协议 Smoke 技术验收 PASS**，已通过 PR #7 合并。

- 复用[预检](BUSINESS_LLM.md#b04-双协议准入)及 A09 独立 BM25 排名。按 Distractor、Pooled Context 顺序，固定 Smoke 20 题、seed 42、Top-10、1,200 码点及原 Prompt。最大输入上界分别为 2,025、1,987 Token。北京 Qwen3.8-Flash 关闭思考，每题每协议重新生成一次，未复用 B03 预测。
- 40 次请求全部成功，预留、派发与结算一一对应。峰值并发 10，无重试、限流、未派发或未知用量。总耗时 9.372 秒，含排队和结算，不含预检和评分。累计预留 102,800 Token，实用 18,142（输入 16,866，输出 1,276），未超 80 次、205,600 Token、900 秒上限。名义费用 ¥0.016938，实付上限 ¥0，平台免费扣量与实际账单待核。
- 每协议固定分母 20。官方脚本正常退出，无告警。断网复算两组各 12 项聚合指标及逐题诊断一致，新增调用 0，原产物摘要不变。

| 协议 | Answer EM / F1 | SP EM / F1 | Joint EM / F1 | CER@10 → 装箱后完整 | 标准句命中 / 引用 | Token | 耗时 |
|---|---|---|---|---|---|---:|---:|
| Distractor | 45% / 55.67% | 25% / 55.07% | 15% / 44.90% | 18 → 11 题 | 25 / 33 | 9,101 | 5.669 秒 |
| Pooled Context | 45% / 57.00% | 25% / 61.62% | 20% / 45.23% | 17 → 9 题 | 26 / 32 | 9,041 | 3.704 秒 |

- 按 Answer EM 配对，双对 7 题，仅 Distractor 对 2 题，仅 Pooled 对 2 题，均未严格匹配 9 题。按装箱后完整证据配对则分别为 8、3、1、8 题。65 条引用均可回映，语义支持性待核。
- 按 Joint EM 未命中的最早可确认缺口，两协议依次为检索不全 2/3、装箱损失 7/8、证据完整但答案未匹配 3/2、证据完整且答对但引用不符 5/3。优先研究装箱保留及引用完整性。样本仅 20 对，不能据此断言因果或推广至最终评测。
- 复用此前断网回归 `pytest tests --data-root=/workspace/deeprag-data` 257 项通过，失败、错误、跳过均为 0，含新增 10 项。覆盖模拟乱序、全 80 次预留上界、协议切换、截止时间、未决停发、连续恢复、评分和产物篡改。本轮未重跑。B03 原获批版本历史回放 12 项一致，20 份原证据未变。
- 仓库外证据根目录 `/workspace/deeprag-data/`。回归和预检见 `acceptance/b04-b05-lmDSe6ce/`，封存源码、账本、预测和评分见 `runs/b04-e1-smoke-paired-v1/`，断网复算、完整指标和配对明细见 `acceptance/b04-live-42QTOJx7/` 下的 `replay.json`、`report.md` 与 `matched.json`。

## B03 离线回放修复 · 2026-12-27

- 预检与回放曾要求 HEAD 等于开发基准。现核验 Git 祖先关系和[指定版本对](../policies/b03-replay-v1.json)，在线及恢复授权未放宽。历史账本只读，缺失或损坏的产物不补写。详见[准入与恢复](BUSINESS_LLM.md#b03-单题准入与恢复)。
- 工作区离线专项 105 项通过，失败、跳过均为 0。覆盖 B03 原 17 项及新增 7 项、Qwen 49 项、并发与账本 32 项，未选固定负载性能对照。独立临时仓库提交后复验 B03 24 项全部通过，含原受影响 9 项，不重复计数。
- 提交前后对原单题各离线回放一次，完整结果和 12 项官方指标与历史回放一致。20 份原始运行与验收文件内容和修改时间均不变。源码、配置、数据、产物或基准不兼容均拒绝。未读取密钥、调用模型或产生费用。证据位于 `/workspace/deeprag-data/acceptance/b03-replay-fLqtkSMl/`。开发分支未提交，等待持久化授权。

## Phase 1B · B03 首题真实验证 · 2026-12-26

[PR #5](https://github.com/Anpunph/DeepRAG/pull/5) 已合并。工作分支 `feat/phase1b-online-smoke` 从远端 main 的 `11423ac6b60dac516cf28a5bc02e13c0845e09d5` 创建。B03 单题工程验收 **PASS**，随后通过 PR #6 合并。

- 冻结 Smoke 首题，Distractor、E1 BM25、Top-10。重算排名和请求摘要与历史基线一致。装箱 1,190/1,200 码点，8 条可见句。北京 Qwen3.8-Flash 关闭思考，1 次实时请求，HTTP 200，0 重试。结构校验、引用回映、官方评分及独立诊断通过。离线复算 12 项一致，新增派发 0。
- Answer 和 Joint 的 EM 均为 0，F1 均为 0.8。模型返回常用名，标准标注多一个名字词项。Supporting Facts 的 EM 和 F1 均为 1。两条引用分别支持出生日期与合作关系，覆盖全部两条标准证据。未据此重试或调参。仅有单题结果，不能推断整体质量。
- 输入 466、输出 35、共 501 Token，缓存命中 0。名义费用 ¥0.0004673，付费上限 ¥0，实际账单待核。建索引与查询 1.05 ms，生成 2.053 s，含准备和评分的端到端 2.332 s。按单题用量、并发 10、每协议两轮且零重试外推，双协议 40 题次约 20,040 Token，生成约 8.2 s。未测真实并发、尾延迟和限流。
- 离线回归 220 项通过，失败、错误、跳过均为 0，含 17 项 B03 测试。未执行全分片准入、全语料、整批 Smoke 实验及其他集合评测。同步更新 AGENTS 的分级验证、复用与技术决策规范。
- 仓库外 `/workspace/deeprag-data/acceptance/b03-v1/` 保存测试日志、版本、预检、真实结果和复算证据。`/workspace/deeprag-data/runs/b03-smoke-first-distractor-v1/` 保存运行清单、独立账本和脱敏输出。见[回放命令](../README.md#b03-单题验证与回放)及[准入约束](BUSINESS_LLM.md#b03-单题准入与恢复)。

## Phase 1B · B02 审核修复与回归 · 2026-12-26

- 修复两项阻塞缺陷。配置加载时拒绝非正整数等非法 K，保留 K 大于候选数量时的评分行为。模拟账本 v3 在发布前封存完整指标摘要，恢复时逐项核对运行、事件、样本及输出，详见[完成校验](BUSINESS_LLM.md#配置与完成校验)。
- **离线回归 PASS**。原 189 项及新增 34 项全部通过，失败、错误、跳过均为 0，耗时 154.62 秒。覆盖仅剩摘要的指标文件、截断、缺失、篡改、跨运行及样本错配。发布中断后可从账本重建，重复恢复结果一致，无重复请求或结算。双协议 Smoke 基线与四组 A09 配置摘要一致。
- 按 [README](../README.md) 的完整离线测试命令复验。证据在 `/workspace/deeprag-data/acceptance/b02-qwen-v3/`，包括 `full.log`、`regression.xml`、`stamp.json` 和 `candidate.sha256`。下方固定延迟对照属于上一轮模拟。B01 账户与使用许可待核实，B03 未授权，真实模型调用及费用均为 0。独立分支待人工审核与合并。

## Phase 1B · B02 千问切换与异步验收 · 2026-12-26

在 `feat/phase1b-llm-adapter` 上继续工作。起始 HEAD 与上列基准一致，暂存区为空。上轮 26 份未提交候选文件 SHA-256 全部匹配，先保留仓库外副本。前一版 Kimi 方案、173 项测试和证据留在 `acceptance/b02-offline-v1/`，仅供历史追溯。

- **B01 PARTIAL**。负责人已选定北京 `qwen3.8-flash`，关闭思考。实时接口、结构化输出、限流、试用规则及[数据政策](BUSINESS_LLM.md)已查核，未验证账户或真实服务。
- **B02 离线 PASS**。沿用 A08 接口、A09 排名校验与装箱。原检索及 Mock 照常运行。业务模拟按样本有界并行，单题串行。共享 HTTPX 客户端，SQLite 事务同时结算及保存规范化结果。未修改冻结样本或 A07 评分规则。无真实密钥读取、样本外发、模型调用或费用。
- **完整回归 PASS**。Python 3.12.14 按 uv 锁文件离线重建，HTTPX 0.28.1。189 项通过，失败、错误、跳过均为 0，耗时 156.21 秒。包括 Phase 1A 的 92 项、配置和适配器的 81 项、并发及切换的 16 项。双协议 Smoke 逐条排名与 A06 一致，A09 四组历史配置摘要一致。上轮 88 项离线评测证据复核通过。并发测试另用内存网络后端验证三次 HTTP 请求复用一条连接。
- **B03 NOT RUN**。仅在核实北京试用余额、有效期、用尽即停、账户限额、输入上界及数据与自动评测权限后，申请单题授权。未批准付费、Batch 或 Final。

### 固定延迟模拟结果

每档相同 100 条合成排名，请求固定等待 100 毫秒，实测峰值均达到配置值。每档 100 次成功、零重试、限速等待 0 秒，排序后结果和请求集各自的 SHA-256 完全一致。另用合成标签核对四档调度下 A07 原脚本与独立诊断的 12 项指标。真实 API 性能与问答质量尚未验证。

| 并发 | 秒 | 成功题/秒 | 加速比 | 平均 / P50 / P95 毫秒 |
|---:|---:|---:|---:|---:|
| 1 | 11.092 | 9.02 | 1.00× | 102.34 / 101.53 / 106.11 |
| 5 | 2.259 | 44.27 | 4.91× | 101.91 / 101.71 / 103.10 |
| 10 | 1.263 | 79.21 | 8.79× | 102.07 / 101.78 / 103.80 |
| 20 | 0.810 | 123.41 | 13.69× | 102.05 / 101.87 / 103.56 |

按并发 10、假设每题 2–5 秒、无重试及额外限流，以 `ceil(题数/10) × 单题延迟` 估算单协议生成部分。Smoke 20 约 4–10 秒，双协议 8–20 秒。Development 100 约 20–50 秒。Final 500 仅作规划，约 100–250 秒，最坏用量可能超出免费试用额度。以上不含检索、评分及导出。

[复现命令](../README.md)。证据目录 `/workspace/deeprag-data/acceptance/b02-qwen-v2/` 内，`sources.log` 与 `official.sha256` 记录官方依据，`full.log`、`stamp.json`、`effective.json` 记录回归与版本，`comparison/comparison.json` 记录性能，`comparison/c*/` 保留各组模拟账本与输出，`candidate.sha256` 为工作树候选文件清单。

## Phase 1A 第三批 · 离线评测

继续使用原始 7,405 条快照、`quarantine-v1` 及 `manifest-v2`。本轮仅在受控准入的同一批 Smoke 20 题运行实验，未重跑 Development 榜单，Final 封存，Reserve 不参与。模型调用及费用均为 0。全新环境按 uv 锁离线复建，Python 3.12.14。工作树实现摘要（沿用第二批计算范围）为 `723f5393898b55134d08c28d0836bcb743a869d5017e0e16fa836484c0ad975a`，uv.lock SHA-256 为 `bf1bbf86f52445e00edec6ebb432d019c61acd99d57437068aabf45703f46206`。

- **切片回归 PASS**。4 句、窗口 3、重叠 2、隐藏原句 0 和 3，修复前仅一个 ID 并触发 `CHUNK_COLLISION`。现用原始窗口边界区分两个重叠块，均仅可还原第 1、2 句，句级统计与装箱各去重。保留冲突检查。无重叠规则不变。对照 `bm25-v1` 的 21 个 Smoke 作用域、全部切片、语料及索引版本、40 条完整榜单和 322 + 6,203 个匹配分数，顺序及数值一致。确定性检索指标一致，计时单列。历史基线的 39 份文件校验通过。
- **A07 PASS**。同版官方脚本和 Apache-2.0 许可证均从 GitHub Raw 获取，HTTP 200，零重定向。提交 `3635853403a8735609ee997664e1528f4480762a`，脚本 SHA-256 `d35fc91a6db21d791dbdda11daf3856e9359f5701d54e3eefba20d88fecc02c0`。审读本地副本后使用 ujson 5.13.0 和独立临时目录执行未修改脚本。14 组手算 × 12 项与官方和独立诊断最大绝对差 0，包含 Joint F1=1/2 的非对称 P/R 例。故意缺少顶层表时脚本退出 1，错误按预期阻断评分。解析失败、缺字段、显式空列表、非法引用、重复 ID 均有独立测试。
- **A08 PASS**。检索与 Mock 进程均只收白名单字段，最小环境、Python I/O 限制及独立评分边界沿用 A05，不宣称内核级沙箱。BM25 前 10 块按序装入 1,200 个 Unicode 码点，含标题、引用标记和换行。超限原句不分配引用。固定 Mock 仅返回摘要派生答案及前两个可见短 ID。每协议 20/20 题成功，40/40 个引用可回映，评分告警 0。
- **A09 PASS**。两个协议 × 两种模式 × 全新或暂停恢复共 8 次运行。恢复组第 7 题后检查 7 成功、13 未执行，续跑两次最终均为 20 个成功终态、20 次尝试，失败 0。全新与恢复的预测和评分目录逐字节一致。全部 8 次独立离线复算一致，测试中禁用工作进程验证复算路径。另用合成故障覆盖写入中断、在途结果未知、超时重试、拒答、并发启动、版本变化及损坏产物。运行器仅面向 Linux 单机 Smoke。

### 真实检索与装箱差异

| 协议 | CER@1/3/5/10 | 码点最小–最大 | gold 句命中 → 装入（共 47） | 逐题保留率 | 装箱后句召回 | 装箱后完整率 |
|---|---|---:|---:|---:|---:|---:|
| Distractor | 0% / 45% / 70% / 90% | 1,110–1,200 | 45 → 36 | 77.50% | 74% | 11/20 |
| Pooled Context | 0% / 35% / 50% / 85% | 1,096–1,200 | 43 → 33 | 76.67% | 71% | 9/20 |

两组均有 20 题命中过至少一条 gold 句。保留率按[评测计划](EVALUATION_PLAN.md)逐题计算后取均值。固定装箱使完整证据分别减少 7、8 题，未据此修改参数。以下仅为 Mock 接口验证，全部 Answer 与 Joint 指标均为 0，SP 的 EM/F1/P/R 分别为 0.0500/0.4293/0.4750/0.4017 和 0.0500/0.4593/0.5000/0.4350。官方与独立诊断最大绝对差不超过 1.12e-16。未验证真实业务问答效果。

### 验收与复算

- 最终版本 pytest 全量收集 92，92 通过，失败、错误、跳过均 0，耗时 155.35 秒。命令见 [README](../README.md)。外部根目录为 `/workspace/deeprag-data`。已审脚本放在 `upstream/hotpot/`，受限运行产物在 `runs/a09v2-{Distractor,Pooled}-{fresh,resume}-{retrieval_only,mock}/`。已发布目录只读复算，新运行须换 ID。
- `acceptance/evaluation-v2/` 下 `tests.sh`、`commands.sh` 为实测命令，`full.log`、`campaign.log` 为对应记录。`before.log` 和 `source.log` 保留缺陷复现及上游来源。`verify.py` 用 A06 受限参考独立核对装箱后证据，另存 `comparison.json`、`official-hand.json` 和 `verification.log`。`results.sha256` 记录运行产物和证据摘要，`candidate.sha256` 记录交接时的变更文件。先期试运行留在独立目录，未混入最终结果。

## Phase 1A 第二批 · bm25-v1

[PR #2](https://github.com/Anpunph/DeepRAG/pull/2) 合并后的 `main` 为 `0f49bea4042a1f783523d71b2ba6d4983b054b45`。第二批从该基准创建 `feat/phase1a-retrieval`，保留并补充已有 AGENTS.md 修改，随后通过 PR #3 合并。下文为第二批及更早的历史记录。

本轮是受控准入子集上的真实检索实验。没有生成、官方问答评分或模型 API 调用。检索使用工作树代码，基准提交不含新实现。`src/deeprag` 下 Python 源文件、pyproject.toml 和 uv.lock 的逐文件 SHA-256 表经规范 JSON 计算得 `03805896a2ee5fef7fbbcf7558d2fee85c2703cd2f530ab79f1f62978081ad02`。锁文件 SHA-256 为 `38c08dc05d1b4774d1c4b8901627d62a3e01f6cec4bf72e289a0ee59845da9a8`。

- **A04 PASS**。核对原始文件和第一批七项摘要，重验授权与整树。Smoke 和 Development 参与 ID 互斥，各协议按相同 ID 及顺序运行。隔离、Final 和 Reserve 均未进入语料或检索。每种协议核对 805 和 4,080 次原句来源往返，47 和 245 条支持事实全部可定位。共享开发池合并一份相同文档，保留两处别名，4,078 个不同原句位置。每题独立范围均有 10 篇文档。检索进程只接收可见投影与问题，拒绝额外字段和 Python 文件打开。环境无法创建独立挂载，未宣称操作系统级沙箱。
- **A05 PASS**。共 122 个作用域。按固定参数与标题加原句建库，反序重建后 240 条完整榜单的 ID、顺序及分数严格一致。独立脚本按词频和每个作用域的 IDF 复核了 166,391 个分数，绝对容差 1e-11、相对容差 1e-12。
- **A06 PASS**。四组真实查询均有完整结果。两个人群的分母在 Smoke 均为 20、Development 均为 100。离线复算 14 个输出文件逐字节一致，另用独立公式核对各 K 指标。数据范围不同，不能将两种协议间的差值归因于算法优化。

### 索引和时延

Linux x86_64、Python 3.12.14、uv 0.13.9、PyArrow 25.0.1、rank-bm25 0.2.2、NumPy 2.5.5。实例配额 4 核、32 GiB。串行逐作用域运行，检索进程 OpenBLAS 单线程。每个索引首次构建后测一次首查，再将所有查询跑三遍，不用结果缓存。下表报告首查与预热均值/P50/P95，均为毫秒，首查不含建库。两个池各只有一次首查。预热每个协议分别 60 和 300 次。内存为 tracemalloc 重建留存合计/最大单次峰值，单位 KiB。详细定义见[评测口径](EVALUATION_PLAN.md)。

| 集合与协议 | 索引数 | 文档去重前 → 后 | 块 | 块词数 P50/P95 | 建库合计 ms | 内存 KiB | 首查 ms | 预热 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Smoke · Distractor | 20 | 200 → 200 | 328 | 57/97 | 30.88 | 1397.6/148.2 | 0.501/0.372/0.863 | 0.288/0.139/0.918 |
| Smoke · Pooled | 1 | 200 → 200 | 328 | 57/97 | 22.30 | 1201.4/1703.2 | 4.810/4.810/4.810 | 2.203/2.075/3.495 |
| Development · Distractor | 100 | 1000 → 1000 | 1688 | 56/99 | 136.88 | 6909.0/218.9 | 0.644/0.421/2.021 | 0.255/0.166/0.700 |
| Development · Pooled | 1 | 1000 → 999 | 1687 | 56/99 | 105.57 | 5621.0/8238.5 | 17.340/17.340/17.340 | 18.306/16.198/31.245 |

### 真实检索指标

四组语料完整覆盖率均为 1，各级条件召回等于全样本召回。文档与块列依次为 Recall@K、MRR@K 和 NDCG@K。句级依据前 K 个不同块评分。完整召回列同时适用于 CER 和 CCER。末列列出完整召回题数与已覆盖但漏检题数，未覆盖和技术异常均为零。

| 集合与协议 | K | 文档 R/MRR/NDCG | 块 R/MRR/NDCG | 句召回 | 完整召回 | 找全/漏检 |
|---|---:|---:|---:|---:|---:|---:|
| Smoke · Distractor | 1 | 0.4000/0.8000/0.8000 | 0.3875/0.8000/0.8000 | 0.4017 | 0.00 | 0/20 |
| Smoke · Distractor | 3 | 0.7500/0.8667/0.7412 | 0.6875/0.8500/0.7106 | 0.6900 | 0.45 | 9/11 |
| Smoke · Distractor | 5 | 0.8750/0.8667/0.8032 | 0.8375/0.8625/0.7760 | 0.8400 | 0.70 | 14/6 |
| Smoke · Distractor | 10 | 1.0000/0.8750/0.8544 | 0.9625/0.8708/0.8275 | 0.9650 | 0.90 | 18/2 |
| Smoke · Pooled | 1 | 0.4250/0.8500/0.8500 | 0.4125/0.8500/0.8500 | 0.4100 | 0.00 | 0/20 |
| Smoke · Pooled | 3 | 0.6750/0.9000/0.6945 | 0.6375/0.9000/0.6720 | 0.6350 | 0.35 | 7/13 |
| Smoke · Pooled | 5 | 0.8250/0.9125/0.7697 | 0.7500/0.9125/0.7279 | 0.7550 | 0.50 | 10/10 |
| Smoke · Pooled | 10 | 0.9750/0.9125/0.8277 | 0.9250/0.9125/0.7981 | 0.9300 | 0.85 | 17/3 |
| Development · Distractor | 1 | 0.4500/0.9000/0.9000 | 0.4400/0.8900/0.8900 | 0.4427 | 0.00 | 0/100 |
| Development · Distractor | 3 | 0.7500/0.9417/0.7663 | 0.7267/0.9300/0.7457 | 0.7342 | 0.47 | 47/53 |
| Development · Distractor | 5 | 0.8400/0.9417/0.8114 | 0.8117/0.9325/0.7889 | 0.8117 | 0.63 | 63/37 |
| Development · Distractor | 10 | 1.0000/0.9417/0.8724 | 0.9283/0.9337/0.8344 | 0.9275 | 0.86 | 86/14 |
| Development · Pooled | 1 | 0.4200/0.8400/0.8400 | 0.4100/0.8300/0.8300 | 0.4090 | 0.00 | 0/100 |
| Development · Pooled | 3 | 0.7100/0.8967/0.7210 | 0.6717/0.8867/0.6911 | 0.6767 | 0.39 | 39/61 |
| Development · Pooled | 5 | 0.7700/0.9012/0.7510 | 0.7400/0.8912/0.7259 | 0.7417 | 0.51 | 51/49 |
| Development · Pooled | 10 | 0.9100/0.9037/0.8050 | 0.8617/0.8926/0.7738 | 0.8617 | 0.74 | 74/26 |

按表内四组顺序，完整词项匹配榜的文档/块 MRR 分别为 0.87500/0.87083、0.91250/0.91250、0.94167/0.93375、0.90371/0.89393。

### Development 失败分析

- K=10 时逐题与共享池分别有 14 和 26 题未找全。遗漏的 15 和 29 个相关块均有词项交集，排名中位数为 14 和 19，最末为 18 和 1,492。未发现零交集导致的相关块丢失。保留停用词会让弱词汇关联也产生交集，不能据此排除语义表达差异。
- 在这两组漏检题中，分别有 13 和 23 题的前十块只包含部分必要文档，反映多跳证据缺口。分别有 1 和 3 题命中了必要文档却缺少其中的证据块，1 和 2 题存在同文必要证据跨块。信号可重叠，尚未对照其他切片参数，不能断定边界是原因。
- 从逐题找全变为池内未找全的 15 题中，有 9 题的前十块出现了原题范围外的文档。反向有 3 题从漏检变为找全。语料干扰、IDF 与平均块长均可能影响排名，未改变配置或筛选题目。

### 复现与证据

- [README](../README.md) 给出完整命令。真实基线运行 ID 为 `bm25-v1`，重跑使用新 ID。仓库外 `/workspace/deeprag-data/runs/bm25-v1/` 中按集合和协议分目录。manifest.json 记录输入与版本，catalogs.json 保存可见切片，private 下的别名与评分参考仅限可信侧。events.jsonl 和 predictions.jsonl 分别保存索引测量和逐题榜单。evaluation 下保存汇总、逐题指标、失败记录及配对统计。
- 验收目录为 `/workspace/deeprag-data/acceptance/retrieval-v1/`。全新虚拟环境按锁离线同步，pytest 9.2.0 共收集 62 项，通过 62，失败、错误和跳过均为 0，用时 86.68 秒。含原有 50 项、新增 11 项合成与 1 项真实语料测试。详见 sync.log、full.log、run.log、score.log、replay.log 及独立复核脚本 independent.py 和结果 independent.json。

## 第一批受控隔离与重新验收（历史）

**Phase 1A 第一批受控复验通过，等待人工代码审核与单独持久化授权。** 仍在 `feat/phase1a-data`，HEAD 为 `d1653923ea2adc8ea1d01bb7d514f653aca37123`。接手时 3 个已修改文件、19 个未跟踪文件均在，暂存区为空。未提交、推送、创建 PR 或进入 A04。

批准来源为项目负责人本轮发出的《DeepRAG · Phase 1A 第一批受控隔离与重新验收》第 1、3 节。授权仅适用于 `quarantine-v1` 及下表政策摘要。实施前已按授权原文独立复算，再由独立常量核验候选文件。专项审核中，固定 HF 分片的原始列与加载器均确认一个标题唯一匹配的越界事件。[Issue #47](https://github.com/hotpotqa/hotpot/issues/47) 与 [Issue #2 的开发集评论](https://github.com/hotpotqa/hotpot/issues/2#issuecomment-463211990) 提供交叉证据，没有确认正确替代标签。保留原文、所有标签及 ERROR，仅变更正式准入资格。未读取历史诊断清单成员。

| 任务 | 状态 | 本轮实测 |
|---|---|---|
| A01 | PASS | 复用固定 HF validation 分片，来源清单、27,452,575 字节、SHA-256、schema、7,405 行和禁网复读通过。原锁离线复建，无新增依赖 |
| A02 | PASS | 7,405 = 7,404 合法 + 1 ERROR，合法中有 49 条空句警告。1 条物理记录、1 次错误事件。严格路径隔离 0、未解决 1。授权路径隔离 1、未解决 0。两者候选数均为 7,404 |
| A03 | PASS | 从准入集合独立重新分组，正式发布后再次重验并原样复用。9 个文件内容、时间戳和 inode 保持不变。正式分母仅供后续一致配对，未评测效果 |

按 [README](../README.md) 运行。verify 返回 0，audit 返回 1，无政策 split 在首次发布前和发布后均返回 1。显式传入政策的 split 两次均为 0，先 published 后 reused。任务身份由输入决定，正式清单在仓库外 `/workspace/deeprag-data/frozen/1908d6afbbead072334abe2965f91bd2709910ab/fccf7d0d19829d0cb7bae388624a633e5551f373933b44f0961011a3bfa070e7/manifest.json`。审计和运行记录另存于 `trusted/<revision>/revalidation-v2/`。

种子 42、阈值 17/20。候选对 18,388，精确计算 5,148 次，精确重复组和近重复匹配均为 0，7,404 个单例分量，无传递合并和大组告警。分组耗时首次 2.258 秒、复用时 1.267 秒。Smoke 20、Development 100、Final 500、Reserve 6,784，目标偏差为零。集合间样本和组交集均为零，隔离混入为零，按 ID 验证并集等于 7,404 个准入 ID。Final 保持封存。不得将受控子集评测称为完整官方验证集成绩。

### 实测摘要

前三项对全部 7,405 条原始数据独立重算，与历史值一致。后续字段按 [DESIGN](DESIGN.md) 的正式范围计算。

| 字段 | SHA-256 |
|---|---|
| snapshot_digest | `c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6` |
| unlabeled_content_digest | `c2d68029b03d653a5b28b221a0468cb9dfcc9e1bd6034845a08d8d818dd46bf4` |
| gold_digest | `36cf9403c76b0095b5f402189353ecafbcae47f269d013b4113ee3a5ed261710` |
| split_identity_digest | `d3a3a287ed5c6e988556b7fb59abf99b8b1e1496fbfb5493109e8616eb798cc7` |
| manifest_digest | `ffb90e0b10135d586745172625e6e5b63f3f2726a3d82c1a84ac1c0005bc69ff` |
| quarantine_policy_digest | `b47ebe571bf9225b223e2fe30d4e425821b47b3751d7ab8f794ff95c9d8f48be` |
| eligibility_digest | `1f9b288476ef2786227530338ce4d428fd643103f734f36bcb7dc4996f8457f1` |

### 复验方法与可追溯证据

在 README 的子 Shell 环境中，复用原有 uv 缓存，另建虚拟环境。Python 3.12.14、uv 0.13.9、PyArrow 25.0.1、pytest 9.2.0。uv 离线限制包管理，pytest 另在应用层禁止连接和 DNS。实际命令如下。

```bash
export TMPDIR="$(mktemp -d /tmp/deeprag-retest.XXXXXXXX)"
export UV_PROJECT_ENVIRONMENT="$TMPDIR/venv"
uv sync --locked --no-build --offline --link-mode=copy
uv run --locked --offline pytest tests --data-root="$DEEPRAG_DATA_ROOT" --tb=short --durations=8 -p no:cacheprovider
```

共收集 50 项，纯合成 33、只取真实异常身份的受控内存变体 11、真实分片 6，全部通过，失败、错误、跳过均为 0，耗时 104.97 秒。受控变体与真实分片均需提供数据目录，不能把 17 项全部当作真实端到端测试。项目 [T01–T20](TASKS.md) 复验依据如下。

| 仓库外证据，均在 `/workspace/deeprag-data/acceptance/controlled-v2/` 下 | 验证范围 |
|---|---|
| `verify.json`、`full-snapshot.json`、`suite-1798208716.log` | T01–T06、T09、T17。另见 test_snapshot、test_hotpotqa、test_real |
| `strict-audit.json`、`strict-split.json`、`strict-after.json`、`exits.log` | T07、T20。原始 ERROR 语义、政策缺失与三式守恒，另见 test_admission |
| `first.json`、`repeat.json`、`check.json`、`tree-before.txt`、`tree-after.txt` | T10–T14、T18–T19。独立复算七摘要、四集合核对与原样复用。冲突、中断、其他种子仅在隔离副本测试，政策跨版本用合成输入。另见 test_real、test_splits |
| `read.json`、`rejection.json`、测试日志 | T08、T15–T16。开发投影合法读取、封存及隔离访问拒绝、诊断无回退、伪造政策与标签扰动。另见 test_isolation、test_quarantine、test_admission |

本轮只做数据构建和验收，模型调用 0 次，未读取模型密钥，未改动云端配置。完成工作区、暂存区、未跟踪文件和敏感模式核对。产物均在仓库外，未将真实数据或测试日志加入 Git。文件与接口层防护已经复验，操作系统独立挂载和后续检索隔离尚未实施。

## 首次开发与诊断记录（历史）

**2026-12-25 UTC · Phase 1A 第一批未通过，等待人工处理数据异常。** [PR #1](https://github.com/Anpunph/DeepRAG/pull/1) 已由用户合并。远端 main 和合并记录均指向 `d1653923ea2adc8ea1d01bb7d514f653aca37123`，与文档分支的文件树相同。七份设计文档逐项一致。以此建立本地分支 `feat/phase1a-data`，开始前无已有改动。本批代码、测试与文档尚未提交或推送。

### A01–A03 首次结果（已由受控复验更新）

| 任务 | 状态 | 实测和边界 |
|---|---|---|
| A01 固定快照 | PASS | 核对上游许可 CC BY-SA 4.0、路径、大小和 LFS OID。HTTPS 从 huggingface.co 跳转至 us.aws.cdn.hf.co，仅下载一次 validation 分片。实际 27,452,575 字节，嵌套 schema 及 7,405 行通过，断网可复读 |
| A02 结构审计 | PARTIAL | 7,405 = 7,404 通过 + 1 ERROR。通过行含 49 条 EMPTY_SENTENCE 警告，保留原始零基句子编号。独立列式检查 18,005 条支持事实，确认 1 条 SENT_ID_OUT_OF_BOUNDS。无文件级故障。双格式、三视图及标签扰动在合成数据上验证 |
| A03 分组与划分 | PARTIAL | 只发布受限诊断。正式入口返回 UNRESOLVED_RECORD_ERRORS，正式冻结 BLOCKED。真实样本没有对开发入口开放，未进行效果评测 |

**当时首个未决事项**是人工审核越界标注，决定是否授权有来源依据、可独立追溯的纠错方案。当前快照、标签和契约均保持原样，未剔除异常行或把它改为无标签。未获决定前不发布正式清单，A04 无法开始。

### 数据与复现

- `hotpotqa/hotpot_qa` 的 `1908d6afbbead072334abe2965f91bd2709910ab`，`distractor/validation-00000-of-00001.parquet`，固定 labeled。仓库外的 `/workspace/deeprag-data/trusted/<revision>/` 下，`distractor/source.json` 和 `acquisition.json` 记录来源与获取信息，`audit.json` 记录逐行状态和原因，`diagnostics/seed-42/manifest.json` 保存诊断分组和顺序，`runs/` 保存耗时。诊断记录不作为正式清单。切换环境后应按 [README](../README.md) 复建并重新核验。
- 已执行 README 中的 `fetch`、`verify`、`audit`、`diagnose` 和 `split`。首次通过同一 `acquire` 函数下载，之后 `fetch` 复验并复用。当前 `audit` 和 `split` 均返回 1，其余返回 0。仅在可信构建路径处理全量数据，诊断保留全部 7,405 行，包括那条结构可读但证据越界的原始记录。未生成真实开发视图或 Final 评测包。
- 规范化采用 Unicode 15.0.0、NFKC、casefold、标点转空格与合并空白。问题字符 5-gram 集合的 Jaccard 阈值为 17/20。前缀索引得到 18,393 个候选对，长度剪枝后进行 5,149 次精确计算。精确重复组和近重复匹配均为 0。连通分量共 7,405 个，每组 1 条，无传递合并或大组警告。实现以超过最小目标 20 条作为大组预警条件。该方法不能排除所有语义重复。
- 另以相同规范化规则在真实问题上做无剪枝复核，为每个 5-gram 分配唯一整数，对所有 27,413,310 个无序对逐一检查文本相等和集合交并比。用时 114.179 秒，精确与近重复匹配均为 0，与优化结果一致。汇总见仓库外的 `/workspace/deeprag-data/acceptance/all-pairs.json`。
- 种子 42 的分组耗时首次 2.843 秒，复跑 5.357 秒。Smoke 20、Development 100、Final 500、Reserve 6,785，诊断样本与组分别互斥且覆盖完整。种子 43 使用单独目录，种子 42 的确定性结果保持一致。时间和路径不参与摘要。

### 诊断摘要

按 [DESIGN 第 2.3 节](DESIGN.md) 计算。版本为 `hotpot-v1`、`sample-v1`、`content-v1`、`gold-v1`、`group-v1`、`split-v1`、`manifest-v1`。以下记录使用种子 42，标签摘要包含未修正的原标注。

| 字段 | SHA-256 |
|---|---|
| snapshot_digest | `c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6` |
| unlabeled_content_digest | `c2d68029b03d653a5b28b221a0468cb9dfcc9e1bd6034845a08d8d818dd46bf4` |
| gold_digest | `36cf9403c76b0095b5f402189353ecafbcae47f269d013b4113ee3a5ed261710` |
| split_identity_digest | `9165c3d034e427402a0de05063f17fa6fc06af2bfc3244468ecfb45f577034f7` |
| manifest_digest | `8dd7724742db907cd64505daaf7f086830c49f9d12033518e7f801e88b965f15` |

### 验收证据

Python 3.12.14、uv 0.13.9、Git 2.56.1。Linux 实际安装 PyArrow 25.0.1、pytest 9.2.0、iniconfig 2.3.1、packaging 26.4、pluggy 1.7.0 和 Pygments 2.21.1。锁文件还包含 Windows 条件依赖 colorama。用例与 [T01–T20](TASKS.md) 多对多对应。

| 证据 | 覆盖范围 |
|---|---|
| `tests/test_real.py` | T01–T07、T10–T15、T18、T20。真实断网解析、损坏副本、审计守恒、拒绝冻结及全量诊断复跑 |
| `tests/test_snapshot.py` | T04、T05、T16。模拟中断、并发合法文件、错误 schema、重定向和目录限制 |
| `tests/test_hotpotqa.py` | T07、T09、T20。合成双格式语义、必需标签、重复 ID 全部冲突行、结构错误及警告 |
| `tests/test_isolation.py` | T08、T12–T15。标签扰动、只读投影、合成版本保护和拒绝越权。未验证操作系统级独立挂载或共享检索池 |
| `tests/test_splits.py` | T10–T13、T18、T19。朴素对照、等号、短文本、传递合并、整组顺延、空集及完整性 |

### 离线复建与检查

在 README 所列环境变量和外部数据根目录下执行以下命令。首次并行测试因 pytest 临时目录清理冲突，出现 1 个失败、6 个初始化错误。已移除共享清理配置，将真实分片测试副本放入独立临时目录，另建全新环境完成复验。

```bash
export TMPDIR="$(mktemp -d /tmp/deeprag-offline.XXXXXXXX)"
export UV_PROJECT_ENVIRONMENT="$TMPDIR/venv"
uv sync --locked --no-build --offline --link-mode=copy
uv run --locked --offline python --version
uv run --locked --offline pytest tests --tb=short --data-root="$DEEPRAG_DATA_ROOT" --durations=4
```

- T17 使用已缓存的锁定依赖离线复建。收集 32，合成 29、真实分片 3，全部通过，失败、错误和跳过均为 0，总耗时 105.36 秒。测试期间禁止 Python socket 连接和域名解析。日志在仓库外的 `/workspace/deeprag-data/acceptance/clean-pytest.log`。数据质量阻塞仍然存在。
- T16 检查工作区、暂存区、未跟踪文件内容和锁文件下载地址。模型调用 0 次，未读取真实模型凭据，未修改云端配置。变更限 README、TASKS、PROGRESS、最小工程、数据模块和自动化测试。原始分片、标签、清单、虚拟环境和缓存均未进入 Git。当前未暂存、未提交、未推送、未新建 PR。

## Phase 0 最终修订交接（历史）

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
| B03 后 | 单题已合并，实际账单待核 | 历史复算使用独立获批版本 |
| B04–B05 后 | 双协议已合并，平台账单与免费扣量待核 | 如需复核，按 README 使用 PR #7 合并版离线回放 |
| 2 | 第一批开发授权、实际账户限额、可锁定模型版本和存储能力 | 设计合并并核验基准后按批授权。首选 Lite 对齐精确参照，按资源与瓶颈决定是否升级或延期 ANN |
| 3–5 | 固定与自适应路径是否有效，拒答和证据阈值 | 在开发集和独立挑战集验证成本、覆盖与误拒，再冻结配置。优先双人，单人记录依据和偏差，未决项单列 |
| 6–7 | 服务与工具版本、最终样本规模、批量预算及扩展实验 | 核对发行版和契约，复核 FlashRAG 排序与 CUDA 依赖。用户批准运行清单及费用后才解封 Final；P2 可推迟 |
