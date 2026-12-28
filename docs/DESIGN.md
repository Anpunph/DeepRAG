# 系统设计

Phase 1 已验收离线与真实 Smoke 路径，Phase 2 已验收 E1–E4 检索。实测范围见[进度记录](PROGRESS.md)，上游依据见[源码证据](UPSTREAM_ANALYSIS.md)。[Phase 3 固定两跳](#phase-3-固定两跳)已实现离线计划和查询决策，尚未执行多跳检索。数据协议和统计口径见[评测计划](EVALUATION_PLAN.md)。

## 1. 边界与依赖

```mermaid
flowchart LR
    S[快照校验与划分] --> C[原句与语料快照] --> I[分块与索引]
    S --> Q[无标签问题]
    Q --> R[策略与预算]
    A[CLI / HTTP / MCP] --> R
    R --> T[检索]
    I --> T
    T --> E[累积证据]
    E --> P[上下文构建] --> G[生成与引用检查]
    E -->|缺口| B[受限补检]
    G -->|需补证| B
    B --> R
    G --> O[封存逐题结果]
    R -->|失败或终止| O
    E -->|证据不足且不能补检| O
    S --> L[隔离标签]
    O --> M[离线评分]
    L --> M
```

上图仅示依赖。运行顺序以第 4、5 节为准。可信构建程序校验标签并隔离写出。评测侧仅用于获准评分、审计与受控集构造。生产路径不能访问评测包、原始带标签样本、划分规则或样本难度。受控集构造只交付去标注后的不可变语料视图。

**建议目录，按需建立**。`src/deeprag/` 下采用以下分工，仓库根部另设 `tests/`、`configs/`（无密钥）和必要的 `scripts/`。Phase 1 不创建后续阶段的占位目录。

**实施时机**。A01–A03 仅做最小 Python 工程与依赖锁、文件校验、临时写入与原子发布、JSON 清单、稳定结构与身份映射、明确的异常、确定性抽样和必要的 pytest 测试。不预建抽象层、工厂、注册器、插件系统或空模块。后文均按阶段实施。A09 使用单写者 JSON 事件账本与原子检查点完成实验续跑，涉及真实计费时才引入并发费用预留和结算。多层模型缓存随对应调用引入，LangGraph 状态恢复留到 Phase 4，完整 API 治理和生产监控留到 Phase 6，分布式缓存按实际需求另评。

| 模块 | 职责与依赖方向 |
|---|---|
| `domain/`、`settings.py` | 不可变 ID、请求、结果、错误与非敏感配置。领域对象不导入框架客户端 |
| `data/`、`indexing/` | 独立构造程序读取 raw，校验并写只读视图。索引器只读语料快照，写版本清单 |
| `adapters/`、`storage/` | 模型、检索存储、缓存及账本的具体实现，满足上层小接口。隔离网络和序列化 |
| `retrieval/`、`query/` | 检索编排、融合及重排，查询改写与依赖计划。只接收领域输入和注入的适配器 |
| `evidence/`、`workflows/` | 选句、上下文、证据判定与引用。应用服务组合以上能力，先线性后按需上图 |
| `tools/`、`api/` | 将应用能力投影为工具、MCP、FastAPI。核心模块不导入传输层 |
| `experiments/`、`evaluation/` | 前者冻结配置、发起与记录请求，后者在预测封存后单独读 gold 和预测。离线重算不能调用模型 |

Python 3.12 与 uv 是首选起点，以锁文件和干净环境验证依赖。边界用 Pydantic 严格校验并禁止多余字段，Pydantic Settings 仅在对应入口按用途加载，不全局自动读取 .env。内部简单记录可用 dataclass。用 pytest 做离线验收，重型评测器、数据库、服务依赖分组隔离。LangChain 只在确需其协议适配时局部使用，避免跨版本耦合；不整体引入 FlashRAG。Graph RAG、训练、OCR/多模态、复杂前端、多 Agent、长期记忆和集群部署不在当前范围。

## 2. 数据身份与句级证据

### 2.1 第一批固定数据源与审计

A01–A03 以[既有上游记录](UPSTREAM_ANALYSIS.md)为依据。以下为固定契约。实际复验记录见 [PROGRESS](PROGRESS.md)，首行、目录或 HEAD 响应均不能代替真实分片验收。

| 字段 | 固定预期 |
|---|---|
| `dataset` | `hotpotqa/hotpot_qa` |
| `revision` | `1908d6afbbead072334abe2965f91bd2709910ab` |
| `config` / `split` / `mode` | `distractor` / `validation` / `labeled` |
| `file` | `distractor/validation-00000-of-00001.parquet` |
| `expected_size_bytes` / `expected_rows` | `27452575` / `7405` |
| `expected_sha256` | `c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6` |

A01 在获授权后核实固定 HTTPS 来源、许可、重定向与完整性。每次先复验已有文件的大小和 SHA-256，合法快照离线复用。新文件在目标目录临时写入，独立核对字节数、摘要及实际解析行数后再原子发布，最后原子发布 JSON 清单。下载失败、中断或校验错误不替换有效文件。来源不可用或实际契约有差异时，记录预期、实测及原因，等待决策，禁止静默换版本、数据集或镜像。

A02 将官方 JSON 的 `_id` 与 Parquet 的 `id` 映射为同一非空字符串 `original_id`。官方嵌套对按原序解包，平行列先逐层检查等长及类型再配对，禁止截短。`labeled` 强制校验 answer、supporting_facts、type、level，标签缺失、类型非法或映射失败均不得自动降级。`unlabeled` 仅用于显式声明的合法无标签输入，不生成虚假标签，依赖标签的评分不适用。

| 层级与判定 | 处理 |
|---|---|
| 文件级 ERROR | 大小、摘要、实际物理行数有一项不符，或文件不可解析。单独记文件故障，不能计作一条错误记录 |
| 记录级 ERROR | 问题 ID 缺失或重复，必需字段缺失、类型非法、标题为空、平行列错长、规范化问题为空 |
| 记录级 ERROR | 同题标题无法唯一定位，支持事实标题不存在，原始句子编号非整数、负数或越界，必需标签缺失、无法解析或映射 |
| WARNING | 空句仍能保留原始编号和对应关系。异常大的近重复分量另记组级警告，报告规模并审核划分影响 |
| 正常 | 跨题同标题而正文不同，保留为不同文档 |

物理身份使用固定快照标识、分片名和原始零基行号，先绑定再变换顺序。即使没有问题 ID 也能定位。文件可安全解析时尽量全量审计，包括隔离区内可解析但不合格的文件。先收集每行所有原因，再按 ID 标记**所有**冲突行，不能只保留首条。每个原因按涉及的物理记录分别计数，多错行在 ERROR 总数只算一次。仅 WARNING 的行计入通过。核对 `实际物理记录数 = 通过记录数 + ERROR 记录数`，不把文件级错误算入。无法读全时标明审计不完整。未解决 ERROR 或审计不完整时禁止发布正式划分，不按通过子集偷偷缩小分母。

#### 唯一获批的异常隔离

可信构建程序只接受本次执行授权第 3 节的组合。独立信任依据为 `contracts.py` 的 `APPROVED_POLICY`，值为 `quarantine-v1` 和 `b47ebe571bf9225b223e2fe30d4e425821b47b3751d7ab8f794ff95c9d8f48be`。候选载荷在 [policies/quarantine-v1.json](../policies/quarantine-v1.json)。审批来源、证据和实施结果单列于 [PROGRESS](PROGRESS.md)，变更批准组合须重新授权。

1. 从原始 UTF-8 JSON 拒绝重复键、非有限值、浮点数、类型转换和非对象。键集必须恰好包含 policy_version、dataset、dataset_revision、config、split、snapshot_digest、sample_id、error_code、decision 九个字符串以及 sent_id、sentence_count、expected_error_records、expected_error_events 四个严格整数。布尔值不算整数。按第 2.3 节的 H 计算政策摘要，版本和摘要均需与独立常量相符。参数只指定候选文件，文件自报、环境变量、普通配置无权授予批准。
2. 对固定 labeled 来源重验字节、SHA-256、来源清单、嵌套 schema、实际行数和物理行覆盖。逐次保留 ERROR 事件，然后按物理行归并错误码。只接受批准身份唯一匹配的一行一次 SENT_ID_OUT_OF_BOUNDS，原始样本 ID 重新派生身份，原始标题唯一命中，5 句原文对应非法编号 902。不得以行号、错误类别或总数代替事件核验。异常消失、增加、同码重复或任一不符均拒绝发布和复用。
3. 严格审计保留原始 ERROR、WARNING、标签及非零退出码。唯一决定 `exclude_from_eligibility` 只改变准入。无政策或验证失败时保留全部未解决 ERROR。审计不完整时计数未知。审计完成须同时满足以下三式，只有未解决数为零、授权精确匹配且无其他阻塞时才进入正式冻结检查。

```text
total_records = valid_records + error_records
error_records = approved_quarantined_records + unresolved_error_records
total_records = eligible_records + approved_quarantined_records + unresolved_error_records
```

WARNING 单独计数，仅有 WARNING 的行仍属于 valid_records。当前只隔离错误行，eligible_records 表示合法候选数，不能用它单独判定已获批准或成功冻结。

### 2.2 三层数据视图

| 视图 | 允许访问者 | 数据范围 |
|---|---|---|
| 原始数据视图 | 可信构建程序 | 原始记录、问题 ID、问题、逐题候选标题、原句与顺序、答案、Supporting Facts、类型、难度、来源位置及物理记录身份 |
| 推理数据视图 | 检索器、路由器、生成器和业务工作流 | 不透明 `sample_id`、问题文本、独立 `document_id` 和 `chunk_id`、原始 `document_title`、可见原句及原始零基 `sent_id`。仅按策略需要增加经批准的非敏感字段 |
| 评测与溯源视图 | 仅可信离线评测器及审计程序 | 原始 ID 与稳定 ID 的映射、物理位置、原始文档来源、完整 `source_refs` 和证据映射、标准答案、支持事实、类型、难度及其他评测字段 |

构建程序写入隔离的映射表，推理进程只挂载按白名单投影的只读输入。独立的文件权限、入口和序列化边界共同隔离，哈希 ID 不能替代访问控制。标题是可用知识。禁止向推理入口传递原始数据、原题 ID、答案、支持事实标签、类型与难度、反向映射、来源位置、文档原属问题、可恢复逐题候选关系的元数据或评测专用字段。嵌套字段、缓存、提示和工具输出同样受限。

- Distractor 由可信运行器为当前题绑定候选范围。检索只获得可见文档，不下发题目与来源对照表。
- Pooled Context 中所有题共享同一池。不得按题保留候选分组、来源排序或问题成员标志，不得据此过滤、优先召回或重排。索引只使用独立文档和切片身份。
- A01–A03 验证投影、不可越权读取和标签扰动契约。A04 才验证真实语料池、切片、逐题作用域与跨题隔离。下表中涉及检索、生成的对象按阶段引入。

| 对象 | 必要字段及约束 |
|---|---|
| `DatasetSnapshot` / `SplitManifest` | 固定来源、版本与五类摘要留在可信侧。运行日志分离，不下发完整清单 |
| `QuestionInput` / `GoldRecord` | 前者只有 sample_id、question。后者含 sample_id、answer、supporting_facts、type、level，隔离保存 |
| `SourceRef` | 追溯层记录快照、物理身份、原始段落序号、标题和内容校验，独立语料改用原生记录键。与文档、块、原句的多对多关系留在侧表 |
| `Document` / `SentenceRef` | document_id、document_title、有序原句与原始零基 sent_id。清洗文本另存，不覆盖原文。必要的原文区间 [start,end) 与 offset_map 由追溯层保存 |
| `Chunk` | chunk_id、document_id、document_title、sentence_ids、可见文本。版本、切分区间及来源关系由可信构建清单关联 |
| `Candidate` | chunk_ref、经批准的每路 channel/query_id/hop/rank/raw_score、fusion_score、rerank_input_index、rerank_score。保留检索通道，不附原题归属 |
| `Evidence` | evidence_id、document_id、document_title、chunk_ids、sentence_ids、可见原句及必要的子问题关联。按证据 ID 离线追溯同一句的多个命中块 |
| `Prediction` | schema_version、run_id、sample_id、mode、status、answer、citations、stop_reason、usage、timings、trace_id。citation 关联 claim_span、evidence_id 与具体句引用。原始返回与解析结果分开、受限保存 |

### 2.3 稳定身份与五类摘要

记 `H(x)` 为规范 JSON 对象经 UTF-8 编码后取 SHA-256，输出 64 位小写十六进制。对象键递归按 Unicode 码点字典序排序，分隔符固定为 `,` 和 `:`，无额外空白、BOM 或末尾换行。采用 Python JSON 的 `ensure_ascii=False`、`allow_nan=False` 规则，拒绝非有限数值及非法 Unicode。计数和规则参数用整数，阈值用整数分子、分母。原文不做 Unicode 归一化，问题规范化仅用于分组。除显式排序的数组外均保留原序。

第一版 `sample_id = H({"identity_version":"sample-v1","namespace":"hotpotqa/hotpot_qa","original_id":"<original_id>"})`，其中 `<original_id>` 替换为原始问题 ID 字符串。逻辑命名空间跨等价格式相同。不得引入物理行号、UUID、遍历顺序、标签、revision 或整文件摘要。原 ID 与稳定 ID 的双向表只在可信构建和隔离评测侧使用。分组和划分使用同一 H，字段见[评测计划第 1 节](EVALUATION_PLAN.md)。

| 名称 | 固定输入与顺序 |
|---|---|
| `snapshot_digest` | 固定 revision 下单个原始分片的全部字节直接取 SHA-256，不先转 JSON。外部记录文件名、revision 和字节数 |
| `unlabeled_content_digest` | H 的对象含 `version=content-v1` 和 `records`。按 sample_id 升序，每项为 sample_id、question、documents。每个文档含 document_title、sentences，保留题内原始候选顺序、原句顺序和空句。此关联只在可信构建侧计算 |
| `gold_digest` | H 的对象含 `version=gold-v1` 和按 sample_id 升序的 records。每项为 sample_id、answer、supporting_facts、type、level。支持事实转为有序的 `[title,sent_id]` 对，保留原标注顺序。合法 unlabeled 模式以 null 表示不适用 |
| `split_identity_digest` | H 的对象含 split_version、group_version、seed、targets 和 partitions。targets 为按 Smoke、Development、Final 排列的三个目标数组成的数组，partitions 按 Smoke、Development、Final、Reserve 固定顺序，各项含 name 和分配顺序的 groups，每组含 group_id 与升序 sample_ids。禁止依赖原始文件或标签摘要 |
| `manifest_digest` | H 的对象含 `version=manifest-v1`、dataset、revision、config、split、file、mode、`schema_version=hotpot-v1`、identity_version、expected_size_bytes、expected_rows、expected_sha256 及以上四项同名摘要字段。仅对完整数据清单计算，独立于后续实验运行清单 |

所有摘要排除自身字段。时间戳、下载时间、执行耗时、本地绝对路径、临时目录及其他易变量另存运行记录。打乱内存遍历顺序不改变源文件、稳定身份或确定性摘要。在内存中合法改变标签，仅 `gold_digest` 与依赖它的 `manifest_digest` 应变，重新写出不同文件字节时还会改变对应快照摘要。纯内存操作不改变磁盘 `snapshot_digest`。两种情况下 sample_id、无标签内容、分组和划分均应保持一致，合成变体不能覆盖冻结清单。

#### 正式清单 manifest-v2

保留 manifest-v1 与历史诊断。正式路径将原始文件、无标签内容和标签三个摘要的计算范围固定为全量 7,405 条，包括原始越界记录。划分摘要沿用 split-v1 结构，输入仅来自重新核验的准入集合。

- `quarantine_policy_digest` 为获批的完整 13 字段政策对象的 H，不加入摘要、审批元信息或末尾换行。
- `eligibility_digest` 先拒绝重复 ID，再计算 `H({"version":"eligibility-v1","sample_ids":[...]})`。数组按稳定 sample_id 字典序升序，顺序不受物理遍历影响。
- `manifest_digest` 为清单中 manifest 对象的 H，保留 v1 必需字段，version 改为 manifest-v2，新增 policy_version、上述两项摘要、admission（审计及准入统计）、counts（各集合实得数）及 task（完整输入）。排除自摘要、路径、运行环境和时间。文件级校验表另列，不能自行授信。

正式目录使用 `frozen/<revision>/<H(task)>`。task 包含固定来源、模式、快照摘要、schema、身份、政策及摘要、清单与准入规则版本、规范化及 Unicode 数据版本、gram 长度、阈值、分组、排序、分配规则、集合顺序、目标和种子。Unicode 数据版本决定规范化语义。不得以输出成员或结果摘要另建目录规避冲突。

同一文件系统临时目录写完后，核验完整文件集合、规范字节、实际摘要和成员关系，再以 Linux 原子不覆盖重命名发布。已有同一任务时，先从源文件和候选政策完整复算预期结果，再逐文件核验。缺件、额外文件、链接、篡改、同步伪造自报摘要均阻塞并保留现场。日志与审计证据单独保存。读取也须重新验证，验证失败不得退回诊断目录。可信构建边界仅返回已核验的 Smoke 或 Development 问题或独立文档投影。Final、Reserve、隔离记录和标签映射均不对开发入口开放。

### 2.4 文档身份和证据往返

1. A04 起，`document_id` 由语料逻辑命名空间、原始标题、原句序列摘要及分段版本按 H 派生，不编码原题 ID、物理位置或归属。只有同标题且完整有序原句相同的段落才可合并，全部别名留在追溯表。同标题不同版本、相同正文不同标题分开。不能以正文哈希充当来源。
2. 可信侧将 `corpus_version` 绑定无标签内容、协议、构建样本清单、作用域、去重版本、可见文档与变体清单。原文件与溯源摘要在审计清单独立关联，不因纯标签变动改变检索输入。`chunk_id` 由 document_id、分块版本、有序原句编号和区间派生，实际查找键含 corpus_version。`index_version` 再绑定 chunk 清单、预处理、算法、模型/分词器、维度、距离、参数、后端版本与构建种子。避免相互递归计算摘要。
3. 第一版按原句连续组块，候选为每 3 句一块、无重叠、尾块保留，索引文本用标题和原句。后续比较整段、不同窗口与重叠。空句保留位置。超长句若必须拆分保留原句及偏移，只有区间并集覆盖全句才算完整命中。删除句子用可见位图保留原号，重建派生文本与索引，不能从邻接窗口复活。别名、重叠块和重复来源同步处理。
4. 原始 rank、融合、重排、入模、引用各保留有序 ID 快照。重排请求的 `index → chunk_ref` 表只留在本地。模型只可从最终可见证据的短编号选句，服务端查映射还原标题与句子编号。不得用模糊文本反查、重新断句或让模型猜位置。合并展示时保留可见引用，完整出处由审计侧关联。压缩优先抽取，概述不能产生新的原句身份。
5. 评分侧用每题原始标题和原句编号解析 gold，再校验配套原文与来源。共享语料内标题相同但句子不同不能误记覆盖。另存内部冲突诊断，官方导出仍按原始标题和零基句子编号，不修改官方算法。相同文档、不同分块下都需验证往返。

#### A04–A06 实现与权限边界

- 可信构建程序调用 A03 的只读审计、政策核验、清单重算和整树比对，要求 [A03 正式摘要](PROGRESS.md) 与固定的 `APPROVED_MANIFEST` 一致。只将 Smoke 和 Development 的投影按各自有序来源表还原为候选，核对文档出现次数、成员互斥及隔离排除。原文件、政策和 manifest-v2 只读。
- A03 投影 ID 为 H(标题与原句对象)。A04 文档 ID 单独计算，输入为逻辑命名空间 `hotpotqa/hotpot_qa`、原始标题、有序原句数组的 H 和 `original-sentences-v1`。可信别名表保留投影 ID、样本 ID、物理来源与原段落序号。按题内唯一标题和原始编号正查，再按版本、块和原句编号反查，核对每处原文、位置及别名。切片采用 `whole-sentences-v1`，每三句一块，步长三，保留尾块和空句，长句不截断。区间用原句内 Unicode 码点的左闭右开范围。重叠与隐藏原句仅用于合成验证。
- 块身份与证据身份分开。重叠窗口的块摘要额外绑定隐藏前的原始窗口 `source_window=[start, stop]`，范围为左闭右开。即使两个窗口隐藏后仅剩同一组句子，也保留两个独立块，仍检查身份冲突。无重叠窗口的摘要输入逐字节沿用原规则。句级命中与装箱以文档 ID、原始零基句子编号去重，只有可见原句可回映。
- 每个集合的 Distractor 以单题为作用域，Pooled 以整个集合为作用域。语料版本是作用域规格的 H，绑定协议、集合、有序参与 ID、问题摘要、去重与切片规则、变体及按 ID 排序的文档和块。来源及标签单独校验。索引版本绑定语料版本、可见块序列与完整 BM25 配置。规格、投影映射、句到块的映射摘要和索引摘要保存在受限运行目录中。
- 每个作用域启动全新 Python 进程。只通过标准输入传入不透明版本、按块 ID 排序的可见切片和问题文本。检索器无法按题 ID、原题归属或标签过滤。启动时仅传源码路径和线程设置，导入依赖后用 Python 审计钩子拒绝文件打开、目录枚举、套接字及子进程调用，读文件探针必须被拒绝。该机制防止应用层误读，不能替代操作系统对不可信原生代码的隔离。检索结果落盘后，另起评分进程读取受限侧表。
- `BM25Index.search` 在已绑定的作用域上返回有序命中，携带文档和块 ID、原句编号、可见文本、名次、分数及语料和索引版本。持久化时每题保存版本及有序的块 ID 与分数，数组下标加一即原始名次，按作用域查可见目录还原其余字段。

### 2.5 最小接口提案

以下为逐阶段的类型签名草案。load_snapshot 和 build_documents 只供可信构建程序使用，export_hotpot 只供离线评分程序使用。输入集合有序，Scope 由可信运行器绑定，仅传必要的版本与可见范围句柄，不传原始归属或评测元数据。CallContext 只持截止时间、预算句柄、追踪 ID，不含 gold 或密钥。

```text
load_snapshot(manifest: DatasetSnapshot) -> Iterator[RawRecord]
build_documents(records: Iterable[ContextRecord], scope: Scope) -> Iterable[Document]
chunk(document: Document, policy: ChunkPolicy, scope: Scope) -> Sequence[Chunk]
resolve(chunk_ref: ChunkRef, sentence_ids: Sequence[int], scope: Scope) -> Evidence
Retriever.search(query: str, scope: Scope, top_k: int, ctx: CallContext) -> Sequence[Candidate]
EmbeddingAdapter.embed(texts: Sequence[str], role: EmbedRole, ctx: CallContext) -> EmbeddingBatch
RerankerAdapter.rerank(query: str, candidates: Sequence[Candidate], top_n: int, ctx: CallContext) -> RerankBatch
LLMAdapter.generate(request: GenerationRequest, ctx: CallContext) -> GenerationResult
answer_question(item: QuestionInput, scope: Scope, ctx: CallContext) -> Prediction
export_hotpot(predictions: Sequence[Prediction], manifest: SplitManifest) -> OfficialPredictions
```

网络接口采用异步调用，离线 Mock 遵守同一结构。返回批次均带 usage 和服务可提供的版本号。GenerationRequest 包含最终 messages、可选工具定义、输出 schema 及生成参数。GenerationResult 区分文本、工具请求、结束原因和用量。Prediction 的 mode 区分 retrieval_only、mock、online、replay。只在合法回答时填充 answer，拒答或异常显式记录状态，官方导出规则见评测计划。

## 3. 检索与模型适配

- **BM25**。1A 已固定 rank_bm25 的 BM25Okapi，k1=1.5、b=0.75、epsilon=0.25，记录英文大小写处理与词边界规则。构建和查询共用 tokenizer。每题或共享范围单独计算统计量，不能用全局 IDF 冒充逐题索引。按词项相交识别无匹配，不以 score>0 过滤。分降序后按稳定 ID 排序。内存扫描超预算时比较 bm25s 等倒排引擎，单列变更。
- **生成**。1A 的 A08 Mock 用固定输入映射产生可追踪测试输出，不读取标签。1B 已在获批 Smoke 范围内验证 Qwen3.8-Flash 的结构化输出和用量。兼容 API 优先，合规自部署为备选，需另核实硬件和权重许可。任何切换均需审批和新版本。Coding Plan 仅限交互编程，绝不作为候选回退。适配层按 [AGENTS](../AGENTS.md) 实施用途隔离，业务模块不硬编码端点、名称和密钥。

### 3.1 Phase 2 检索边界

以下是[三批任务](TASKS.md#phase-2-多路召回与检索优化)的接口设计。前三批已实现独立检索、RRF 同池重排与可信离线诊断。实际交付及延期项见[进度](PROGRESS.md)。沿用[上游核查](UPSTREAM_ANALYSIS.md)的 PyMilvus 单路搜索与本地融合路线。E1 保留上面的词项匹配规则。新策略使用第 2.5 节的异步接口，`Candidate` 以 [Hit](../src/deeprag/retrieval/bm25.py) 为主体，来源明细独立保存。`Retriever.search(query, scope, top_k, ctx)` 核验范围后调用已绑定索引的 `search(query, top_k)`。入口要求 K 为正整数，按连续名次返回至多 K 个不同命中，空榜、候选不足和失败分开记录，不填充。

| 现有边界 | 实现与扩展约束 |
|---|---|
| [配置](../src/deeprag/config.py) 只接受 bm25 | 当前通过独立版本化的 dense、hybrid、diagnostics 配置和入口区分各组，不改变历史运行身份。沿用安全 YAML、脱敏快照、默认离线及独立授权。旧配置按旧 schema 校验，不改 B03/B04 的配置摘要或授权范围 |
| [受限 worker](../src/deeprag/retrieval/worker.py) 禁文件、联网及子进程 | 保留审计钩子。由可信运行器核验冻结清单、协议和可见投影，签发限定本次操作的不透明 scope 句柄。纯计算进程仅接收可见块、查询、向量或榜单，无密钥、文件路径、题源归属、标签或外部 I/O 权限 |
| 缓存、远程推理与向量库需要 I/O | 在受限进程外分设窄接口。缓存读写只认受控根目录和已验证键。模型适配器只接收准入文本和调用上下文。Milvus 适配器只接收已绑定集合、预定义过滤条件、向量和 K，禁止传入任意 URI、表达式或路径。构建者可写暂存版本，查询者只读。封榜后评分进程才可关联受限侧表 |
| [运行器](../src/deeprag/experiments/smoke.py)和[检索复算](../src/deeprag/experiments/retrieval.py)按 BM25 配置验索引 | E1 保留旧路径。E2–E4 用新运行清单逐路核验实际索引和输出。并行调度不改变计划顺序，按协议、scope、样本、变体和阶段汇合。正式运行所需通道或重排失败时，保留上游榜，该组记技术失败。仅探索变体可事前声明降级并单列 |

调用端按服务和账户模型限并发、RPM、TPM，受同一批次预算与截止时间约束。沿用第 7 节的事务与原子发布，请求超时取服务超时与整批剩余时间的较小值，到期停发并收尾在途记录。单次派发绑定运行、服务、角色、去重后有序输入摘要、批号、尝试号和唯一预留，另存本地位置映射。先查缓存，同键并发只放行一次，逐尝试按最坏用量预留，已知用量按实结算。禁 SDK 隐式重试。仅确知未发送或服务明确零用量的可恢复错误才可在预算内退避重试，建议至多一次，429 服从 Retry-After 和共享冷却。鉴权、超额或费用未知时停发，超时且发送不明保留占额，恢复先核账。坏响应不得作为缓存命中，即使已收费也不盲目重发。

### 3.2 向量与精确检索

**第一批实施**。沿用 Phase 1 的受限 worker 和默认 BM25 配置。[Dense 独立配置](../configs/dense.yaml)经同一严格解码器校验。可信运行器从摘要固定的 A06 产物构造可见投影，以语料、索引、问题摘要绑定当前查询。BM25 在原受限进程执行，Dense 由受信代码调用绑定的本地库，矩阵只做同一集合的独立数值复核。标签、别名和标注侧表只在可信侧处理。封榜后独立评分。

**P2-01** 沿用 `EmbeddingAdapter.embed(texts, role, ctx)`。Query 用原问题，Document 用 [Chunk](../src/deeprag/retrieval/chunks.py) 的可见索引文本，标题一次，原句按序以空格连接。首版不加前缀、不改大小写。按角色分别拒绝空白项，验证模型长度、批条数及总量，超长单项阻止该计划，禁止静默截断。按[服务契约](#34-siliconflow-服务核查)发出文本数组。

- 要求响应条数等于输入条数，整数 index 恰好覆盖 0 到 n−1，拒绝布尔、缺失、重复、越界。允许乱序，先按 index 复原，再按本地映射展开重复文本。核对模型身份、用量，逐向量检查 1,024 维及有限实数。转 float32 后再查溢出、非有限值与零范数，按 L2 归一化并复核单位范数（首版绝对误差 ≤ 1e-5），整批通过方可发布。
- 按第 7 节以规范序列化的内容摘要查向量缓存。在同一权限域内仅相同角色、同版同文共享计算，保留不同块的独立身份。分片附有序键、形状、dtype 和字节摘要，续跑核验分片和账本后只补缺失项。服务商、模型、维度、归一化或共同预处理改变时重算两侧向量、重建索引。只改查询处理则仅失效查询向量及下游。只改文档则复用未变向量，重建受影响的索引版本。不可锁定的模型遵循第 7 节的批次隔离。

[实际向量化](../src/deeprag/experiments/vectorize.py)限制在单一授权批次。同一角色、同一授权域去重不改变文档或查询身份。模型版本不可锁定，不跨批复用不透明版本。固定 [BAAI 分词器](https://huggingface.co/BAAI/bge-m3/blob/5617a9f61b028005a4858fdac845db406aefb181/tokenizer.json)（MIT，只加载已校验 JSON，禁用截断和填充）。本地计入特殊标记，单项预留 `ceil(1.1 × tokens) + 8`，按 32 条或预留累计 8,192 先到者分批。后者是保守工程限制。SQLite 独占写锁与事务将调用结算和有序小端 float32 分片一并发布。原始预留、失败、结算和指纹留痕。第 51、52 次 429 的例外仅对原计划和两条不可变收据生效，经负责人向平台核实为零用量后才允许各重试一次，保留原状态及摘要，账本读取时附加核账结论。其他未知状态仍阻断。

**P2-02** 当前实例 Linux x86_64，CPU 配额 4 核、内存上限 32 GiB、可用盘约 60 GiB。Development 共享池 1,687 块的原始向量约 6.59 MiB，未含索引、进程和构建峰值。先选单机 Milvus Lite 文件库。获批实施时锁定客户端与后端，核实平台、FLAT、COSINE、过滤和重启能力。需要多进程共享、服务化、Lite 不支持的索引或一致性能力时再申请 Standalone 及持久卷，重建要求见第 7 节。不能启动只交付矩阵参照，Milvus 单列受阻。

| 方案 | 取舍 |
|---|---|
| Milvus | 一条路线覆盖向量集合、标量过滤、精确与条件性 ANN，先验证 Lite 到独立服务的兼容成本 |
| Qdrant | 向量与 payload 条件过滤适合在线检索，当前无引入第二套存储的需求 |
| Elasticsearch | 全文与向量一体化适合已有搜索集群，换用其词法引擎会改变 E1 统计 |
| pgvector | 适合复用 PostgreSQL 事务和关系过滤，当前无既有关系库依赖 |
| FAISS | 适合进程内向量索引，权限过滤、服务化及持久化需自行组织 |

每个 `(corpus_version, dense_index_version)` 使用独立 collection，名称由版本派生，关闭自动主键。字段为 `chunk_id`（VARCHAR 64 主键）、`vector`（FLOAT_VECTOR 1024）、`document_id`、`corpus_version`、`vector_digest`（各 VARCHAR 64）。完整原句编号、可见区间和别名留在本地同版目录。Distractor 每题预绑定自己的集合，检索前核准版本与合法块范围。Pooled 按划分整池搜索，不存原题归属过滤字段。禁止全局取 K 后过滤。返回 ID、原始相似度，越域、重复主键或版本错配拒绝发布。以版本和块 ID 查回文档、可见文本、原句编号与区间，按第 2.4 节往返校验。

- 新版本先写暂存集合，按主键幂等写入，持久化并等待索引就绪。校验可见性、行数、完整键集、向量摘要及回读值，关闭重开后复验相同查询和过滤，再原子切换只读指针。增删不污染旧版本，新清单排除删除项。恢复时校验全部版本和分片，损坏则隔离，按清单重建。
- **P2-02 精确验收**。以固定顺序的 float32 单位向量矩阵与查询点积为精确余弦参照。Milvus 用 FLAT + COSINE，高分优先，首版在每个获批作用域取全榜验证。首版逐 ID 绝对误差上限 `1e-5`，检查全部合法 ID、分数及 Top-K。仅对 FLAT 返回且通过校验的完整集合，用同版向量复核，按参照分降序、块 ID 升序确定 E2 榜。保留 FLAT 原分与原序，分别标记两种分数来源，不能将复核榜标为 Milvus 原生排名。比较后端直接 Top-K 与参照，只有参照分差不超过两倍误差上限的候选可发生边界互换或逆序。逐项记录，超差、漏项或边界未能核实均不通过。不得用参照补回缺失项。报告全取复核成本与直接 Top-K 耗时，避免混算。
- **P2-03 统一入口**。将已对齐的 Dense 榜与原 BM25 榜分别接入第 3.1 节的检索接口。同一 scope 的 E2 独立结果和 E3 的 Dense 输入应基于同一索引、分数来源和排序规则。

### 3.3 融合、重排和回放

**P2-04** 在同一 scope 并行运行 BM25 和 Dense，按[固定对照](EVALUATION_PLAN.md#phase-2-检索对照)分别取深度。以同版 chunk_id 为键，路内完全相同的返回先按首次出现去重并连续编号，再验唯一性，分数或身份冲突报错。跨路同一块保留两份贡献。对并集内每块计算 `RRF(c) = Σᵣ 1/(60 + rankᵣ(c))`，从 1 起，缺席贡献 0。固定通道顺序求和，仅在同一查询内融合，不跨跳混分。按分降序、块 ID 升序，无词项匹配的合法空榜可贡献零。保存双方原分、名次、分项贡献、融合分、名次和截断点。归一化加权仅作可选独立变体，不能混入主线。

**P2-05** `RerankerAdapter.rerank(query, candidates, top_n, ctx)` 使用同一有序融合池。空池直接返回空榜。基线每次只发一个问题及有序的 Chunk.text 数组，优先一次送完整池，要求 `top_n=实际送入数`。若需分批，只在有服务保证或获批的整池与分批对照验证同对原分可比、全池排名一致后按冻结边界拆分，逐批全返、偏移回映后全池排序。否则阻断该规模的 E4，不能把各批局部 Top-K 拼成全榜。按模型分词及服务模板预检每个查询文档对，首版禁止内部隐式切分或截短，无法确认时不放行。将来显式截断需另立变体，记录可见范围及损失。

本地保存批内 `index → 池位置 → chunk_id`，按 P2-01 的整数全集规则检查，另验 `relevance_score` 为有限实数。重排缓存按第 7 节再绑定批次边界及服务切分参数。回映后保存重排前后名次、变化和分数，得分仅用于排序。每批请求记用量、耗时和失败，逐题汇总全池成本避免重复记账。失败不以原序冒充重排。

**统一校验**。[flow._validate_ranking](../src/deeprag/experiments/flow.py) 与 [evaluation/retrieval.py](../src/deeprag/evaluation/retrieval.py) 共用按版本分派的[排序校验](../src/deeprag/retrieval/order.py)，代码和策略白名单选契约，不能让预测自选。旧 E1 保持原判定。新单路和 RRF 也按分降序，同分按块 ID 升序。重排契约 `rerank-order-v1` 从已封存的融合池重建父名次，校验池摘要和完整重排榜的一一置换，按 `(-原始重排分, 父池连续名次, chunk_id)` 排序后截取。拒绝未知契约、伪造父排名、非有限值和跨域记录，不加微扰。逐阶段快照附 `requested_depth, actual_depth, exhaustive, order_version, parent_digest`。父池内全排只表示对该池完整。

[Lite 适配器](../src/deeprag/retrieval/lite.py)使用 PyMilvus 2.6.15 和 Milvus Lite 2.4.12。对缺键增量写入，冲突值或错误版本拒绝复用。受损库隔离保留，从已校验的分片向新的空目录逐作用域 `stage`，关闭后重开 `verify`，核对全榜与原生 Top-K。只在全部作用域通过后发布 `active.json`。原始全榜、矩阵排序、Top-10/50 直接检索和错位记录分别保存。不可自动覆盖旧库、补发远程请求或以矩阵替代后端。

**历史隔离**。BM25 版本生成不变，Dense 版本按第 2.4 节再绑定向量清单与后端构建参数。融合和重排结果身份绑定两路索引、输入榜摘要、作用域、策略和排序契约，候选深度变化只失效相关下游，不重建无关索引。E3/E4 用同一封存父池，不共享最终预测。新运行独立记录基准、源码、锁、配置、数据、模型及依赖摘要，跨版只读复算，禁止跨版续跑。

[code_stamp](../src/deeprag/experiments/benchmark.py) 对 `src/deeprag/` 下的 Python 文件、`pyproject.toml` 和 `uv.lock` 计算摘要，新增模块也会改变摘要。保留 A06/A09 的原清单和对应代码快照，B03 用 `7ddf9b439e0bed7730b892fe83d9899556c19f1a`，B04–B05 用 [PR #7 合并版](PROGRESS.md)和同版锁独立检出。逐项验证生产者、读者、祖先关系及产物，不扩展旧授权、不改写旧摘要。E2–E4 回放只读封存榜、父池、映射、调用事件和同版参考，离线验证融合、重排顺序及评分，不连接向量库或模型。需要新读者时另审明确的版本对和回放用例。

### 3.4 SiliconFlow 服务核查

2026-12-27 复核中国站公开资料，未登录账户或调用模型。

- **模型公开规格**。[模型目录](https://www.siliconflow.cn/models)和[价格页](https://www.siliconflow.cn/pricing)将下列两个非 Pro 型号列为免费。按完整 modelName 定位，页面元数据为 `contextLen=8192`，`modelInfo` 的 Level 0–5 均列 RPM 2,000、TPM 500,000。8,192 指模型上下文，不能据此确定整批总量或每篇净可用长度。
- **账户实际权益**。[限流说明 §§1.4–1.5、2.1、2.5](https://api-docs.siliconflow.cn/docs/userguide/faqs/rate-limit-and-upgradation)按账户、分模型限流，同一模型的多个密钥共享限额。类别表仅给参考值，启用动态限流时以实时规则为准，超限可返回 429。调用前核实实名资格、实际可用型号、限流和并发上限。

| 服务及官方依据 | 拟用请求、返回和边界 |
|---|---|
| [Embedding](https://api-docs.siliconflow.cn/docs/api/embeddings-post) · `BAAI/bge-m3` | POST `https://api.siliconflow.cn/v1/embeddings`，仅传 model、input、encoding_format=float。官方页面内嵌请求定义 `EmbeddingsClassicRequest.properties.input` 的字符串数组分支明确规定 `minItems=1`、`maxItems=32`，单项还受上下文限制。`dimensions` 仅适用于文档所列 Qwen 系列。BGE-M3 不发送该参数，1,024 维只用于返回校验和向量存储。按 data 中的 index 回填 embedding，核对 usage |
| [Reranker](https://api-docs.siliconflow.cn/docs/api/rerank-post) · `BAAI/bge-reranker-v2-m3` | POST `https://api.siliconflow.cn/v1/rerank`，model、query、documents、top_n、return_documents=false，不传 Qwen 专属 instruction。`RerankClassicRequest.properties.documents` 的数组分支规定 `minItems=1`，未列 `maxItems`，最大篇数待核。长文可按片取最高分，max_chunks_per_doc 默认 1,024 是单篇片数，overlap_tokens 范围 0–80。检查 results 和 meta.tokens、meta.billed_units |

**项目初始配置**。两服务并发各 4，Embedding 批量 32 与上述数组上限相同，Reranker 批量 16 仅为规划值。整池 50 条的请求须先确认服务支持并获批相应配置，不得自行超过生效批量。批次总 Token、查询与文档合计限制、特殊标记、内部切分阈值、跨批可比性、具体 usage 与计价单位均须在实施前或获批小样本中核实。仅允许绑定的 HTTPS 路径和对应 `EMBEDDING_API_KEY`、`RERANKER_API_KEY`，禁重定向、Pro 回退与跨服务借用。未确认价格上限或文本边界则不发请求。

**第二批特例**。独立配置仅在获批的本批预检、派发和核验中将重排批量改为 50，保留第一批原始身份。按 [BAAI 固定分词器](https://huggingface.co/BAAI/bge-reranker-v2-m3/blob/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e/tokenizer.json) 无截断地逐对计查询、块正文和 4 个特殊标记，额外预留 5 Token/对，含余量超过 512 则拒发。512 是保守的项目门槛。首个获批 50 对请求全返才继续，同题不拆批。按 `meta.tokens` 单列实耗，预算按它与 `billed_units` 的较大值核减，不重复相加。跨协议共用带排他锁和原子检查点的账本，未知状态冻结，429 降速且遵守冷却，只有确认零用量的可重试响应或确定未发出才允许重试一次。

按[平台使用协议 §§2–3](https://api-docs.siliconflow.cn/docs/legals/terms-of-service)，限合规个人或内部业务，需具备数据使用及外发权利，检查个人信息、敏感及禁传内容，不规避限制或施加不合理负载。[隐私政策 §一、七](https://api-docs.siliconflow.cn/docs/legals/privacy-policy)说明业务数据不用于模型训练，未开启增强诊断时仅短时处理，仍有安全审核和调用行为日志。开启后可能保存原始请求、响应等，最长 30 天。外发前复核条款适用性、自动化用途、增强诊断关闭状态及授权，禁发标签、来源映射、原始 ID、其他集合或未准入内容。公开价格不构成数据或调用授权。

### 3.5 可信诊断与索引取舍

[诊断入口](../src/deeprag/experiments/diagnostics.py)限 Smoke、Development 已封榜记录。先确认三批根摘要、配置和策略，按 PR #10 合并树中的文件集合核验原读者代码与锁，另将新增源码纳入本次完整代码摘要。校验前两路、融合父池和重排置换后才关联独立参考。深度变体的纯函数只接收可见 Hit、原融合顺序与配置，评分端才与标签相交。对原始作用域仅重算词频和 IDF，逐域比对历史摘要，不建倒排表。发布前复核输入，原子发布到新目录。禁止用第三批读者续发旧请求。详见[评测定义](EVALUATION_PLAN.md#必要证据排名与词项诊断)。

[索引比较](../src/deeprag/evaluation/index.py)按绑定身份核准精确全集和候选，单列边界并列与三类召回。上游必须固定向量、查询、过滤、线程、构建种子和运行条件，真实后端仍需验证其支持的参数范围。构建失败、重启不一致或资源超限都保留 FLAT，不用回退结果计入候选收益。当前仍采用 Milvus Lite 和 FLAT。

| 方案 | 建库与查询 | 内存、增量和过滤取舍 |
|---|---|---|
| FLAT | 存储和每次全扫约 O(Nd)，无训练，精确参照 | float32 原向量约 4Nd 字节。增删简单，强过滤可直接扫描合法子集 |
| HNSW | 从稀疏上层导航到底层候选搜索。M、efConstruction 增大建图代价，efSearch 增大查询开销并可能减少漏召 | 原向量外需图边。支持增量插入，维护图和删除有代价。强过滤可能限制可达性，需核对过滤后的近邻 |
| IVF_FLAT | 训练 nlist 个中心并分桶，增大 nprobe 访问更多桶以换取召回 | 保留原向量和桶表。增量归到既有中心，分布漂移可能重训。过滤后少数桶可能不足 K |
| IVF_PQ | IVF 后分 m 个子空间，各训练 2^nbits 个码字，查询累加近似距离，可能同时损失候选与次序 | 码长约 m×nbits/8 字节，另计码本、桶、ID 和可能保留的原向量。追加需编码，过滤与漂移问题仍在 |

1,687×1,024 个 float32 仅约 6.59 MiB，不能据此推算 122 集合同时加载的峰值。扩容前先分别测空载、单集合、分批加载和全量的 RSS、峰值、磁盘和冷启动。优先按 scope 串行或限量加载、释放闲置集合并保留独立版本核验。若后续考虑物理共库，须保留逐题内容、独立统计、作用域权限和检索前过滤，验证无跨域命中。禁止先全库召回再过滤。本轮未改架构。

## 4. 执行策略与状态机

### 最小路径

1A 先做离线 `QuestionInput → BM25 → ranked_chunks → retrieval_metrics`。另一路以同一上下文走 Mock、解析与导出，不计入真实质量。1B 的 E1 每题一次检索，将固定数量的候选按排名装入统一上限内，保留原句标记。模型返回短答案及支持句短 ID，解析后查可见表形成 Prediction。只做引用结构和来源校验，不提前引入语义反馈。无候选、解析失败和无效引用按预定协议记录，不能用标准答案填补。

#### A08 的离线路径

- `generation.offline.Generator` 仅实现显式 `mock-digest-first-two-v1`。可信端用题目和已封存的同协议排名构建请求。独立进程仅接收问题、最终上下文、允许的短 ID 和输出格式版本，沿用 A05 的最小环境与 Python I/O 限制。没有真实客户端、凭据读取和联网回退。返回请求摘要派生的测试字符串和前两个可见短 ID，空上下文记录失败。
- `whole-ranked-lines-v1` 取 BM25 前 10 块，依排名、块内原序，按原句身份去重。仅对上下文字符串计 1,200 个 Unicode 码点，问题另列。每块第一条纳入的句子同时计入方括号标题及换行，每句计入 `[S1]` 等标记、空格、原文及换行。空白句或整行超限时保留原因，继续尝试后续完整原句。仅纳入后分配连续短 ID。保留检索和入选块、可见句映射、实际长度与上下文摘要。码点只计装箱容量，真实请求另验完整 Token 上界。
- 解析器保留原始响应及失败原因，可信端逐题复核最终可见表，评分器将有效引用还原为原始标题和编号。输出与版本绑定见[评测计划](EVALUATION_PLAN.md)。第 5 节的模型预算和反馈策略留待后续授权。

#### B02 的业务适配边界

- B01–B02 的最新配置约定将独立业务地址和模型的逻辑项 `RAG_LLM_BASE_URL`、`RAG_LLM_MODEL` 映射到 `configs/models.yaml` 的 `llm.base_url`、`llm.model`。只有 `RAG_LLM_API_KEY` 属于敏感值。不读旧地址或模型环境变量，无 Coding Plan 回退。独立白名单锁定服务商、模型、HTTPS 目的地与密钥来源。
- 业务适配器复用 A08 的 `Generator` 和最终可见的 `GenerationRequest`。解析只消费回答正文，禁止存储内部推理。模拟响应单列 `simulation`，不能进入 A09 Mock 或真实榜单。A09 保持零调用，另存公开生效配置摘要。
- 费用使用独立 SQLite 事务账本，避免改写 A09 单写者离线语义。详见[身份、状态、计价和准入条件](BUSINESS_LLM.md)。B02 只做模拟，B03 和 B04–B05 已按各自限定范围执行，后续不得沿用这些授权。

### Phase 3 固定两跳

E5 用普通 Python 顺序调度。先生成两项计划，逐项调用 E4 检索栈，合并两份全池榜后仅生成一次最终回答。E4 保留原问单轮。两组共享原题、同版可见语料、三句无重叠切片和回答契约。研究问题是把必要原句排进可交付位置，分别观察[检索、装箱与问答](EVALUATION_PLAN.md#phase-3-配对设计)。本阶段不按充分性路由、不补检、不改装箱。

#### 计划和依赖

业务模型固定北京 Qwen3.8-Flash，关闭思考。首次调用合并实体与约束提取、分解、改写。仅 Bridge 需要第二次中间调用，抽取实体与支持句，控制器做字面填槽。以下严格 JSON 合约按任务固定版本。解码拒绝额外或重复键、错类型、越界、截断和多余正文，不执行文本指令。字符串按冻结长度和输入上限验收，不静默裁剪。

| 任务及可见输入 | 返回字段 | 验证与用途 |
|---|---|---|
| `plan-v1` 只见原问 | `{kind, anchors, steps}`。kind 枚举 bridge、comparison、simple。anchors 为 `{id, type, text}` 列表。steps 恰为两个 `{id, depends_on, anchor_ids, raw, rewrite, slot}` | 锚点取原文片段，标实体、关系、时间、数量及单位、否定、比较双方及方向、范围与答案类型等。ID 唯一，覆盖原问显式约束，引用可解。控制器另查原问的数字、时间、否定、比较词及名称，避免只检查模型自报清单 |
| `rewrite-v1` 嵌在每一步 | raw 为未改写子问，rewrite 为检索文本，slot 为 null 或固定占位符 `{bridge}` | 每步保留分配的实体和约束，共有约束两边保留。禁止引入无来源专名、数值和相反极性。先验模板，再验实际填槽文本。保留两版、逐项检查及拒绝原因，语义等价须另审 |
| `bridge-v1` 见首跳目标、所需关系及首跳可见窗口 | `{status, candidates:[{entity, relation, refs}]}`，status 为 found、ambiguous 或 missing | 每项必须有可定位的原文实体、计划中的关系及非空局部句号列表。引用必须来自本次窗口。missing 返回空数组，冲突或不能唯一消歧时禁止填槽 |
| `answer-citations-v1` 只见原问和最终上下文 | `{answer: string, citations: string[]}` | 沿用 [Qwen 报文](../src/deeprag/generation/qwen.py)及[官方评分边界](EVALUATION_PLAN.md#3-答案引用与手算测试)。不得传入计划、实体表、中间答案、首跳窗口或未装入的候选 |

计划仅依原问推断，禁用题库类型、难度、答案和支持事实。步骤 ID 固定为整数 1、2，depends_on 只能是空数组或第二步的 `[1]`。anchor_ids 和 refs 为不重复字符串列表，前者指向计划内锚点，后者只认本窗口的短 ID。控制器校验枚举、来源和步间约束，拒绝非前驱、自环、重复或多余节点。以下深度只数有数据依赖的检索链，区别于实际串行耗时。

| kind | 第一次检索 | 第二次检索 | 深度 |
|---|---|---|---|
| Bridge | 检索能确定未知实体的子问 | 仅步骤 2 依赖 1。raw 与 rewrite 各含一个同名槽，以唯一可追溯实体填入目标关系查询 | 2 |
| Comparison | 第一对象及比较属性 | 第二对象及相同属性、时间和单位。两步无槽、无依赖，按题面顺序串行，输入互不读取，可独立执行 | 1 |
| 简单题 | 原问，占第一轮 | 同一目标的保约束独立改写，无依赖。无不同合法文本则保护性停止 | 1 |

首跳 Bridge 对本轮重排前十调用原 pack，独立计 1,200 码点及中间调用 Token。局部引用带窗口命名空间，映射到 `(hop, chunk_id, document_id, sent_id, text_digest)`。同一指称的重复提及合并来源，同名异义不按字符串强合。要求标题或所引句中能定位实体，所引原句可回查，关系与槽位匹配。存在不同候选、相互冲突或无支持时标缺口，不猜测、不展开多分支。保存结构化事实及填槽来源，能检查出处不保证关系真实。第二跳不得将填槽值当作已证明的答案。封存后沿来源分析错误传播，不保存思维链。

**回退与停止**。每轮至多接受一个查询，原问也占一轮。

- 结构合法但改写漂移时退回合法 raw，raw 也不满足约束时只可改用未检索过的原问。整份计划无效时仅执行一次原问并记计划失败。桥接歧义、缺失或窗口空时可将原问用于第二轮，记录依赖未完成。禁止无依据填槽或重新询问模型。
- 派发前对同 scope、策略下的查询作 NFC、大小写折叠及空白归一，保留数字、否定和标点。命中已访问指纹、无新槽且无合法回退或队列空则保护性停止。首跳空榜或看似充分都不能跳过独立步骤。第二轮无新增也要记录零增量，禁止第三轮。
- 逻辑回退或保护早停时，若有合法榜且预算允许，按实际可用榜合并并作答，记录回退路径和部分执行。对已确认完成且结算的无效计划输出才允许内容回退。必需服务技术失败、使用量未知或硬限额触发按故障终止，禁止用其他策略补位。

#### 第一批离线实现

- [任务报文](../src/deeprag/query/tasks.py)使用[独立配置](../configs/planning.yaml)和原有严格 YAML 解码器。仅允许 mock、零预算及显式 HTTPX MockTransport。沿用 chat_session 的无凭据模拟分支和用量解析，两个任务各有提示、Schema 和参数版本，记录配置与实际请求摘要。每次以完整报文 UTF-8 字节数加 128 估计输入，暂限 4,096，最大输出 512，用量检查另留 10。该估计只用于离线边界检查，未核实服务端分词和隐藏开销。无独立改写调用。
- [计划与决策](../src/deeprag/query/planning.py)区分整份计划错误、单个候选检查和实际执行选择。`Plan.valid` 表示原提案全部通过规则，不能用回退成功改写它。`QueryDecision` 留下实际来源、检查、回退路径、依赖是否完成及停止原因。仅成功模拟返回且用量有效才标记模拟结算，传输失败、拒绝服务、用量不确定及超限都不能触发内容回退。模拟收据不代表真实派发或扣费。
- [约束规则](../src/deeprag/query/constraints.py)面向英文。独立识别大小写专名、引号短语、常见关系词、数字与限定词组合、时间、否定、比较和问句类型。比较题按题面顺序分配两对象，共享其他锚点。另从原问去除对象名和常见功能词，将剩余实词和限定词与两步的 raw、rewrite 分别比对。只归一有限的等价表达，如 population 与 number of inhabitants。仅共享类别词不能替代属性检查。未收录的同义改写可能触发回退，词集一致仍需审核语义和修饰关系。
- 桥接先从原问确定待填角色，再核对首问和所引原句。明确的主动句和被动句按施事、受事匹配，名词关系要求能确定所属方向。方向反转、关系不明或有冲突均禁止填槽，按上文回退或终止。模板和字面替换后的查询分别检查。
- [桥接窗口](../src/deeprag/query/bridge.py)只接收已按作用域筛选的可见块。原装箱字符串不改，任务另附窗口专用短前缀，返回引用须带此前缀。核对首问、窗口、输入摘要、局部编号和原句。仅接受单一目标的明确英文关系句式，且实体原文须在句中或当前标题内。同文同指、同一关系的多处直接陈述合并来源。跨文同名、多候选、冲突或无法定位时不填槽。此保守规则会漏掉复杂表达，`semantic_review` 保持 unverified。最终回答继续只接受自己装箱的 S 编号。

#### 动态查询接入

以下是第二批及以后才实施的接口边界。

| 现有约束 | Phase 3 的必要适配 |
|---|---|
| [hybrid_plan](../src/deeprag/config.py) 固定 retrieval_only、50/50/50，并限制 300 次、100 万 Token | 新建独立版本的固定策略配置，白名单只接受预注册的实验臂、深度组合与模型任务。分别绑定 Prompt、Schema、模型版本、路径、限额和准入清单。默认离线零预算，普通配置不签发在线权限，不放宽历史解码器 |
| [封榜入口](../src/deeprag/experiments/hybrid_inputs.py)按原题读 E1/E2 排名 | 可信运行器传承原题的只读 scope 和目录。Distractor 仅本题集合，Pooled 仅同划分共享集合。子题不能指定新 scope、过滤器或数据源。原题榜仅能作为等价输入的封存依赖 |
| [HybridRetriever](../src/deeprag/retrieval/hybrid.py)及[两路检索](../src/deeprag/retrieval/dense.py)已按查询绑定 | 每步以实际文本 q 构造 `Binding(scope, hybrid.version, digest(q))`。受限 Channel 用 q 和原域 BM25 统计量。Dense 注入经验证的 query 向量、`vector_query=digest(q)` 及独立 trace。核对两路索引版本和目录，再并行取榜。现有 Dense 同时做全域精确复核和原生深度查询，内部搜索数、扫描量与逻辑跳数分记 |
| [Embedding](../src/deeprag/retrieval/embedding.py) 的命名空间固定于第一批，未列入 approved 的批次不能发送 | 新配置独立命名空间。仅对合法计划派生的 q 以 query 角色计算本地上界。先验批次总授权，再按步骤将有序文本键、载荷摘要和上限原子登记到准发清单，复用响应校验与位置回填。不得将任意模型输出直接登记 |
| [重排器](../src/deeprag/retrieval/rerank.py)要求已知父池，[原运行器](../src/deeprag/experiments/hybrid_run.py)预排全部请求 | 每步调用第 3.3 节的 RRF，取完整融合池，先封存父序和文本再登记请求。对实际 q 和每块验 `pair_counter + 5 ≤ 512`，复核整池大小、载荷和用量。传 `top_n=实际池长` 保留全排。空池不调用，不拆池、不截句，超界不得换模型 |
| [B04 计划](../src/deeprag/experiments/batch_plan.py)预绑定 Smoke 与 BM25，现有 Qwen 只接受回答且检查可见 S 编号 | 新增独立版本的任务配置、准入与类型化报文投影。plan、bridge 分设 Prompt、Schema、最大输入输出和解析器，不伪造回答。共用传输、用量和限流逻辑。最终回答两组同模型版本、生成参数、系统提示和原问。空上下文不发回答，记缺失 |

**外发边界**。在线前按服务分别批准用途、输入来源、派生规则、硬预算和有效期。Qwen 只接收各任务列出的可见字段和固定指令，向量服务只见准入文本，重排服务只见实际 q 与同域有序可见块及必要参数。实体随查询传给其他服务也属于新外发。先验证实体原文、原句映射、允许的文本范围及敏感内容，不准发的输入阻断并记原因。不得发送内部标识、反查表、题源、受限标签或其他样本信息。

**版本与复用**。依据[第 7 节](#7-缓存持久化与重建)保存原问摘要、协议、scope、样本、变体、步骤、父产物摘要和有效配置。防循环指纹不能作缓存键。查询向量键绑定实际原文和角色，另验返回分片字节、位置与向量摘要。候选榜加绑两路版本、实际 q、向量摘要、深度与排序。重排另绑有序父池、实际文本、打分版本和请求摘要。中间输出绑定确切任务、输入、依赖、模型和 Schema。不同 q 即使同题也不借榜。缓存命中照计逻辑工作量，真实用量只结一次。

沿用同版可见语料和 BM25。动态向量与文档必须同一可证明的编码空间，核对部署版本、分词器、预处理、角色、维度、归一化及索引清单。P2 的服务版本不可锁定，单靠同名、1,024 维或少量近邻接近不能放行。先申请版本凭据和固定锚点复核，按事前冻结的向量误差、同域精确 Top-K 和过滤一致性验收。仍无法证明时停用旧向量，另批在同一受控窗口重编码两端、重建隔离索引并重跑同版 E4，版本漂移即停。重排版本也须可比，旧 E4 仅在全链兼容时作主对照，否则只作历史参照。不得用当前程序放宽旧读者校验。

#### 跨轮交付

1. 每跳保留两路原榜、去重并集、截断融合池及完整重排榜。按轮次、轮内重排名次、块 ID 首见去重得到累计池，原始并集另列。块身份为同域同版 chunk_id，内容或句号不符即阻断。每块保留所有命中轮次、查询摘要、路内分数、排名与池摘要。原句按文档 ID 与原始句号去重。
2. 首版按两个重排榜交替取块。按首次出现的 `(轮内名次, 跳号, chunk_id)` 升序，已见跳过，短榜耗尽后取另一榜余项，连续编号。例如首榜 A、B、C 和次榜 B、D、A，累计首见序为 A、B、C、D，交付序为 A、B、D、C。相同名次首跳优先，重复命中不额外加分。保存各有效父榜摘要及缺失原因，新增独立排序契约，从父榜重建并验证全并集置换。不得套用单榜分序或跨查询加总原分。
3. 不用原问做末次重排。自然配置的并集可达 100 块，超过已验整池 50 块的范围，额外打分既有跨批风险又混入新的排序贡献。新增末排请求与文本对均为零。固定取跨轮榜前十，按 A08 的 `whole-ranked-lines-v1` 从零装箱，最终上下文总额 1,200 Unicode 码点。重新分配局部 S 编号，只凭最终映射回查，禁止跨窗口继承引用。

#### 状态与恢复

顺序为 `plan → retrieve_1 → bind_if_needed → retrieve_2 → merge → pack → answer → seal`。节点持有下表中适用字段，不运行 route、grade、verify 或补检。分别记计划轮数 2、实际进入与完成的逻辑检索数、实际依赖深度、各通道工作量及外部尝试。缓存命中仍占一轮，重试不增加轮数。每步留开始、完成、输出摘要和原因，单题单写者，整批按冻结顺序发布。

- [CallLedger](../src/deeprag/generation/budget.py) 的样本键只容纳一个请求指纹。复用 SQLite 事务与预留规则，新增 `run/protocol/sample/variant/step/service/task` 操作键，首次绑定父摘要和实际请求指纹，再按 attempt 独占预留。批量需保存每个操作到批内位置的映射。原子核对获批全局、服务、实验臂、逐题余额与截止时间，同批重启不重置。执行前校验派生依据，模型无权批准调用。按第 3.1 节超时和退避，最多一次额外重试。零付费依赖已核实的免费及止付条件。
- 未派发可从已验证的前驱继续。派发前持久化预留，完成时将收据、结算与结果摘要关联，原子发布检查点。已结算但下游未写完只从收据补算。发送不明、缺 usage 或孤立预留转未知并冻结，先核账。已知失败区分可重试和终态，终态不重复派发、结算或计分。账本与检查点冲突、配置或版本变化时阻断续跑。
- 封存计划、槽位来源、每跳父榜、回映和可重建输入、预测及事件。保留原运行与隔离版本的只读读者，按[保存与恢复](EVALUATION_PLAN.md#保存和恢复)逐层验摘要。断网复算仅从封存结果重建融合、装箱、诊断与评分，不补发请求、不连库、不读取凭据。历史 B03、B04 和 P2 清单及授权均不修改。

### 多跳与 LangGraph

下表为共享状态及后续节点。Phase 4 才引入 StateGraph 和动态路由，Phase 5 才按证据反馈。状态只含可序列化的事实、决策和资源计数，不保存模型私有推理。大对象按 ID 引用。

| 状态组 | 字段与更新约定 |
|---|---|
| 范围与路由 | run_id、sample_id、scope、question、predicted_complexity、route、policy_version。复杂度来自输入与运行信号，禁用标准类型 |
| 计划 | current_query、entities、subquestions、dependencies、pending、completed、visited_queries、hop。子任务需唯一、无环，已完成节点不可重复扣费 |
| 证据 | ranked_ids、seen_chunks、evidence_by_id、coverage_by_subquestion、conflicts、sufficiency、missing_slots、context_ids。按 ID 合并来源并保留轮次 |
| 限额 | deadline、attempts_by_service、tokens_used、cost_reserved、remaining_budget、max_hops、tool_calls、stagnation。账本单点原子更新，不能用并行分支覆盖计数 |
| 结果 | answer、citations、verification、status、stop_reason、error_code。终态只写一次，日志不含敏感原文 |

节点返回局部更新。并行证据采用按 ID 幂等合并与稳定排序，计划和终态由调度节点单写。每条执行边先检查取消、截止时间、剩余调用与费用；超限、不可恢复异常直接进入 `finalize → END`。

| 节点 | 条件与去向 |
|---|---|
| `start → route` | 固定实验绕过分类。自适应按实体、关系、比较线索和依赖判断。协议明确允许且任务仅需输入信息才走 direct → generate，普通 HotpotQA 要求检索。简单任务走 retrieve，多跳走 plan |
| `plan → next_query` | 拆出独立或依赖子问题，独立项可限并发，依赖项需从已取证的实体填槽并记录来源。改写保留原实体、否定与约束，失败记录并按预设退回原查询。环、无可执行节点进受控终态 |
| `retrieve → merge` | 路由选择检索栈，累积去重候选及新证据。查询指纹含规范化查询、范围与策略。重复查询先跳过，连续无新增或队列空则停止扩展，记录原因 |
| `dispatch` | E5 按固定计划执行，E6 按已选路径和未完成依赖继续，结束后 pack。E7 在检索后进入 grade。提前停止不能被当作完整执行所有轮次 |
| `grade → supplement / pack / abstain` | 逐子问题评相关性、实体一致性、支持、矛盾和缺口，记录对应证据。缺口可补且有预算时只针对缺口生成新查询，回 retrieve。已充分进 pack，证据不足且无可行补检则拒答 |
| `pack → generate → verify` | 基线按排名装入，E7 按第 5 节治理。输出结构校验始终开启。E7 再做主张级验证，失败时仅在有新线索及预算时回补检并重新构建上下文，否则拒答。通过或无需语义验证则 finalize |

将正常规划轮数与不可突破的安全上限分开。E5 固定计划两轮，E6 单轮或有界多轮，E7 可追加补检，候选上限见[实验计划](EVALUATION_PLAN.md)。图 recursion_limit 是最后一道保护，另限制节点步数、补检次数、工具次数和单次超时。真实超时、硬预算耗尽或图异常一律记录系统终止，不伪装为主动拒答。恢复时先核验状态版本及账本，再从无副作用边界继续。

## 5. 上下文与证据反馈

先保留系统消息、工具 schema、问题、输出及安全余量，剩余为证据预算。按模型 tokenizer 计入标题、句子编号标记与分隔符；不支持时采用经校验的保守上界并标记估算。所有实验有硬上限，治理只改变内部选择。

1. 对可见原句去重，保留同文的不同可见文档 ID，原始来源关系仅在追溯侧保留。按相关性、覆盖未解决子问题和新实体的增益选择句组。优先每个必要子问题的最小支持与跨跳桥接句，再按单位 Token 增益补上下文。保留反证，不用重复出现次数代替独立支持。
2. 记录选择前后句 ID、拒选原因、各子问题覆盖和实际 Token。若最小支持集不能装入，报告缺口，不能只截断后宣称充分。实验侧比较压缩前后完整证据保留、Joint F1 和费用。
3. grade 产生 supported、insufficient、conflict 或 unknown 及对应句 ID。检查所有依赖、桥接实体、关系、时间和否定。冲突优先独立来源补证，不能解决则拒答。verify 将答案拆为可核对主张，校验引用存在、实际入模、源句一致以及语义支持。规则与模型意见分别记录，不能只依据生成模型自评。以官方支持事实、受控变体和盲审校准。
4. 结构错误、无效来源与语义不支持分开统计。无效来源绝不作为有效引用展示。因证据不足的主动拒答要求显式原因，不能靠答案为空推断。

## 6. 工具、服务与故障边界

Phase 6 先将 `retrieve_evidence(query, strategy, top_k)` 和 `answer_question(question)` 作为应用入口，策略枚举 bm25、dense、hybrid。重排与验证为内部函数，确有独立消费者时再开放。多跳控制器不得递归调用自身。Function Calling 由模型提出工具和参数，控制器验证名称、schema、Top K、权限与预算，按 call_id 回填可见证据或结构化错误，再决定是否继续。MCP 仅公布经筛选的工具及类型，FastAPI 的候选 POST /retrieve 和 /answer 共用业务入口，不能从外部指定密钥、文件、任意 URL 或越权索引。

- asyncio 按服务设置 semaphore、速率桶、有限队列和取消传播。CPU 检索放到受限工作池。禁止 SDK 和调度器多层重试。仅对确认可安全重试的网络瞬断、429 或部分 5xx 按 Retry-After 或退避加抖动，重试次数和时间均受总限额约束。
- 每次请求先原子预留次数、最坏 Token 和费用，再发出，收到响应按实际用量结算。鉴权、配置、schema、向量维度和永久性错误不重试。计费状态不明时冻结占额、记 pending，核账前不自动重发。批量失败达到预设阈值时停止派发，其余题标未执行并保留。
- 记录 trace_id、stage、attempt_id、耗时、版本、缓存状态与脱敏原因码。服务端区分非法输入、限流、上游错误、超时与正常拒答。断路或降级需显式标记，正式实验禁静默替代。

## 7. 缓存、持久化与重建

缓存分区使用类型、schema、权限域和实现版本，规范序列化后取摘要，输入数组不可排序重排。仅保存必要的受控数据，认证信息永不参与键值或日志。涉及证据的读取都必须通过 scope 校验，离线回放只读。以下测试随对应缓存引入，均属 P0。

| 分区 | 键的其余必要材料 | 失效与隔离测试 |
|---|---|---|
| Embedding | 服务商、端点身份、模型版本、角色、原文、预处理、维度、归一化 | 同文换角色、版本或预处理必失效。仅等价文本向量可共享，是否可检索仍由变体索引决定 |
| Retrieval | 实际 Query、协议与作用域、语料/索引版本、variant、策略、过滤器、各路 K、融合参数和依赖模型 | 同题 BM25 与 hybrid 分离。改变文档、索引或 K 分别失效，删句后旧候选不可见 |
| Reranker | Query、同版 scope、完整有序候选 ID 与实际发送文本、截断、模型版本、参数及 top_n | 相同候选换序、改一段文本或换模型必须重算并验证索引回映 |
| LLM | 服务/模型版本、完整实际请求正文含最终 Prompt、上下文顺序、工具与 schema、消息、生成参数、scope 与变体、实验配置摘要 | 改提示、温度或工具即失效。完整 → 删除 → 恢复分别检查输入和引用，绝不从完整场景取删除场景答案 |
| Experiment Result | 样本 ID、输入摘要、数据与划分、语料、索引、变体、完整解析配置、Prompt、模型、实现提交与锁、重复试次 | 只供同一运行续跑或显式回放。变消融、实现或随机种子须拒绝续接。不同 run 不复用最终预测 |

- 模型版本不可固定时记录 provider、model_id、可得指纹、UTC 时间和运行批次。默认不跨批重用不透明版本结果，漂移新建命名空间。缓存可重放旧输出，不能保证在线再生成一致。错误与不完整写入不作为命中。冷跑、热跑、回放分别断言查找数、命中数、真实请求和账单一致。
- 代码仓库外配置 `data_root`。建议 `raw/<revision>` 存授权文件、来源和校验清单，`splits/` 存 ID，`corpora/<version>` 存原句、映射与切片，`indices/<version>` 存索引描述与向量分片，`cache/<kind>` 存可删除中间结果，`runs/<run_id>` 存清单、逐题事件、预测与指标。原始快照、gold、来源侧表和划分关联清单隔离存放，推理进程只挂载获准的投影视图。数据不可默认跨实例持久化。
- 分片先写临时文件，校验数量、范围和摘要后原子发布。单写者维护 SQLite 账本或等价事务记录，幂等键为 run/sample/stage/attempt。索引构建校验主键、总数与抽查召回，再切换只读版本。新增分片按校验清单复用，BM25 的全局 IDF 随语料重算。中断后隔离未完成写入，禁止按文件存在性跳过已变配置。
- 原始 float32 向量约 `N × 1024 × 4` 字节，10 万条约 391 MiB，未含元数据、索引、备份和构建峰值。按本次 4 核配额、32 GiB 上限、约 60 GiB 可用盘，先小规模精确检索测内存与磁盘峰值。Lite 候选用本地文件，适合单进程开发，验证平台、索引和过滤支持；Standalone 候选用固定镜像和 Compose 卷持久化数据、元数据与对象存储，验证拉取、健康、重启和一致快照恢复。资源不足用精确矩阵对照并注明后端，不能声称 Milvus/ANN 已通过。FullWiki 先测样本外推、保留重建空间，再决定是否另配资源。
- 实例丢失后从已批准的持久存储取回代码版本、锁、清单和受限产物；核验权限、校验和、环境与服务版本。按固定来源重新取得缺失数据，恢复原句、分块及向量，重建索引或恢复一致备份，抽查稳定 ID 与样例排名。重新核对成本和未决调用，仅在配置一致时续跑。缺少向量需重新审批付费构建，缺少原预测不能冒充回放；无法恢复则标记不可复现。
