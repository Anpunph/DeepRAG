# Phase 1B · 千问业务生成与费用边界

核查日期为 2026-12-26。负责人选定千问 AI 平台北京地域 `qwen3.8-flash`，替代此前的 Kimi 方案。正式策略对照固定模型与配置。B02 为零调用离线模拟。B03 仅批准冻结 Smoke 首题的免费试用。B04–B05 单独授权同一批 Smoke 的两个协议，后续评测需重新授权。

## B01 官方核查

| 项目 | 官方依据与项目选择 |
|---|---|
| 模型和接入 | [Qwen3.8-Flash 模型卡](https://www.qianwenai.com/models/qwen3.8-flash)列出中国内地部署、1M 上下文、非思考输入 991K、最大输出 128K。仅用 `POST https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1/chat/completions`。服务商标识为 dashscope。仅单轮实时请求，不使用 Batch、工具或联网搜索 |
| 推理与截断 | [思考模式](https://platform.qianwenai.com/docs/developer-guides/text-generation/thinking)默认开启。HTTP JSON 顶层显式 `enable_thinking=false`，不传旧推理参数。[OpenAI Chat 参考](https://platform.qianwenai.com/docs/api-reference/chat/openai-chat)已将 max_tokens 标为即将废弃。YAML 保留 `max_tokens: 512`，线上报文格式仅使用 `max_completion_tokens=512`。该字段包含思考，官方提示可能偏差 10 Token，预留按 522。length 视作截断，不修补输出 |
| 结构化输出 | [官方指南](https://platform.qianwenai.com/docs/developer-guides/text-generation/structured-output)列出 Flash 系列支持 JSON Schema。严格对象只含必填字符串 answer 和字符串数组 citations。只读 stop 的回答正文，应用层拒绝重复键、非法 JSON 和额外字段。按 A07 保留有效答案，任何不可解析短 ID 使整组证据无效，区分空列表与缺失。禁止保存推理正文 |
| 限流 | [动态限流](https://platform.qianwenai.com/docs/developer-guides/administration/dynamic-rate-limits)列出北京账号三档 TPM 为 500 万、1000 万、2000 万。同账号同模型共享，业务空间可另限，动态模型未给固定 RPM 保证。保留工程上限并发 10、RPM 300、TPM 800,000、单次 60 秒、最多额外重试一次。实际账户及其他占用待核实 |
| 免费额度 | [模型价格](https://platform.qianwenai.com/docs/developer-guides/getting-started/model-prices)列出北京该模型 100 万 Token 试用量，通常有效 90 天。资格、有效期、余额以本账号[权益页](https://platform.qianwenai.com/home/benefits)为准。[免费额度用尽即停](https://platform.qianwenai.com/docs/resources/free-quota)默认关闭，必须先核实已开启。仅北京对应业务空间标准 API Key，禁 Token Plan。余额展示存在分钟级延迟，不依赖页面读数实现止付 |
| 数据处理 | [安全说明](https://platform.qianwenai.com/docs/developer-guides/security-compliance/data-security)要求按接入地域存储、按部署范围推理，传输使用 TLS 1.2 以上，输入输出经内容审核。[产品协议](https://terms.alicdn.com/legal-agreement/terms/common_platform_service/20260423145804812/20260423145804812.html)及[隐私政策](https://terms.alicdn.com/legal-agreement/terms/common_product_agreement/20260423150805928/20260423150805928.html)区分用户业务数据与智能对话。业务数据按指示及法定等例外处理，对话产品另有经同意后去标识化抽样优化条款。尚未确认本账号 API 留存周期、训练设置及本项目自动评测范围。发送方须具备处理与传输权限 |

### 计量与准入

按模型卡实时牌价，每百万 Token 普通输入 0.8 元、隐式缓存命中 0.1 元、输出 2.7 元。[隐式缓存](https://platform.qianwenai.com/docs/developer-guides/run-and-scale/context-cache)不保证命中。若 P 为总输入、H 为命中、O 为总输出，名义价值为 `[(P−H)×0.8 + H×0.1 + O×2.7] / 1,000,000` 元。推理已包含在输出中。缺少命中明细按普通输入保守核算。禁止显式缓存创建，收到异常写入量需核账。货币按 10⁻¹⁰ 元整数记账。模拟使用正数测试额度演练原子预留与结算，不授予任何付费权限。

BM25 前 10 块装箱上限仍为 1,200 个 Unicode 码点。问题、指令及 Schema 等全部输入暂按 2,048 Token 规划，尚未验证分词上界。每次预留 2,570 Token，名义上界 0.0030478 元，含重试每题最多两次。单协议 Final 500 题即使不重试，保守预留也达 128.5 万 Token，超过公开试用量。不得据此启动 Final 或付费补足。

### B04 双协议准入

本批执行前，用户已确认北京地域免费试用有效、剩余至少 205,600 Token 且用尽即停已开启。40 题次已完成，实际输入峰值 520 Token，输出峰值 50 Token。用量与标准价估算见[进度记录](PROGRESS.md)，免费额度实际扣量和账单待核。本次确认不延续至后续批次。

- 批量授权只覆盖冻结 Smoke 20 题，按 Distractor、Pooled 顺序各一次。锁定两套 A09 检索清单及封存结果，核验独立 BM25 统计范围、排序和逐题归属。复用排名，不复用 B03 预测。预检绑定协议、样本、配置、请求及可见引用映射。普通 YAML 不能切换为在线。
- 沿用字节级 BPE 假设。原全字节估算有 3 题次超过 2,048，最高 2,189。对照 B03 请求、封存账目和当前首题请求摘要，固定模型、系统消息、角色边界、Schema 和思考设置均一致。原实测完整输入 466 Token 全部计作固定开销，再加各题完整用户 JSON 的 UTF-8 字节数和 64 Token 余量。不扣除历史题文，也不把字符当 Token。该上界依赖服务端消息模板及分词方式稳定，模板不匹配拒绝预检，实际用量越界停发。两协议最大上界为 2,025、1,987，未调整提示词、证据或预算。
- 在线前确认免费试用覆盖 205,600 Token、用尽即停、凭据和数据权限。只用实时接口，实际付费上限 ¥0。每次预留 2,570 Token，40 次、含重试 80 次分别预留 102,800、205,600，标准价名义上限 ¥0.121912、¥0.243824。按 usage 结算，免费额度扣减及实付须查账单。按 B03 生成耗时与并发 10 估算理想四轮约 8.2 秒，不含限流、重试、网络尾延迟和调度。
- 单批固定根路径与独立启动记录。两协议共用 900 秒、并发 10、300 RPM、800,000 TPM。派发校验预留编号、批次身份、协议、样本、尝试及报文摘要。仅确认连接未发送或明确零用量的 429/503 可再尝试一次。授权异常、额度耗尽、预算不足或未知用量停止派发，保留已有结果和未决占额。恢复核对原截止时间、封存源码和完整事件，禁止换目录重置额度。

### B03 单题准入与恢复

- 负责人确认当前北京账户试用有效、剩余至少 5,140 Token、用尽即停已开启，业务密钥有效且未泄露，并允许本次自动化问答和指定数据处理。上述权益依据当次确认，未读取控制台账单。真实调用使用会话注入的专用密钥。禁付费、Batch、自动切换及静默回退。
- [首题入口](../src/deeprag/experiments/online_smoke.py)校验基准、完整冻结清单与 Smoke 文件摘要，在可信端按首题候选构建逐题语料，核对历史 Top-10 和请求摘要。消息只含固定指令、首题文本和装箱后的短引用证据。沿用 B02 端点与 Schema，逐次验证北京 HTTPS 目标、证书和请求正文摘要。云端仅接受指定的受管 CONNECT 中继，禁用任意代理、重定向与隐式重试。
- 仅显式授权入口可派生单并发在线配置。普通 YAML 不接受 online。按字节级 BPE 保守计量两条消息的 UTF-8 字节，连同角色、ChatML 边界及关闭思考的生成前缀计 1,700，完整 response_format 计 265，另留 64 Token 格式余量。首题本地上界为 2,029，服务实报输入 466。此上界依赖当前模板和序列化方式，不能推及其他输入或服务商内部模板变化。
- 每次最多预留 2,570 Token，每次超时 60 秒，最多 2 次，名义价值按上表结算。实际付费上限为 0，依赖账户用尽即停。账单待核。仅明确未发送的连接失败或明确零用量且可重试的 429/503 有一次重试机会。未知用量保留占额并停发。
- 在线调用及在线恢复仍要求显式授权和原开发基准 HEAD。运行目录固定为 `runs/b03-smoke-first-distractor-v1/`。独立 `online.sqlite` 先原子预留，再一次性标记派发，结算时保存规范化预测。恢复须精确匹配原源码、清单、样本、配置和事件，未知状态须人工核账。不得清空或迁移账本后重发。
- 离线 `check` 与 `replay` 要求 HEAD 等于原基准或可证明是其后代。复核历史清单时，若当前源码摘要与原值不同，仅接受[指定的单向版本对](../policies/b03-replay-v1.json)。两端均覆盖全部 Python 源码、`pyproject.toml` 和 `uv.lock`，此次仅入口及账本读取逻辑变化。保留原清单及账本的生成版本身份，逐项重建并核对配置、冻结数据、排名、装箱、引用映射与请求摘要。该规则不授予在线权限。
- `replay` 只读已封存且已完成 SQLite 检查点写入的账本，复用原排名和预测，对照官方脚本和独立诊断，复核事件、封存摘要和全部输出字节。历史无法追溯、存在未合入的 WAL 或回滚日志、缺少封存记录或输出损坏时停止，禁止回放自动补写。

## B02 实现与复算

- 每次进程启动由 [config.py](../src/deeprag/config.py) 加载三份 YAML。拒绝重复键、别名、自定义标签、未知字段、缺项、非法类型和越界值。配置只含凭据名称。地址与模型不受环境覆盖，服务商、完整 HTTPS 目的地、模型及密钥名须匹配独立白名单。切换模型必须显式匹配价格表，兼容型号仅在模拟中测试。仅获授权时按需读取仓库根目录被忽略的 `.env.local` 中的 `RAG_LLM_API_KEY`，优先于同名环境变量，禁止其他密钥回退。
- A09 原检索和 Mock 命令仍限 Smoke、seed 42、零预算。新建时 mode、protocol 的命令行显式值优先，其余来自 YAML。续跑校验封存选项、工作树、配置和来源。原 config_digest 保持不变，另存 effective_config 和 SHA-256。切片进入语料身份，BM25 参数进入索引版本。旧运行使用对应代码和锁文件复算。
- [样本调度](../src/deeprag/experiments/concurrent.py)复用 A09 排名检查、装箱和独占运行锁。[QwenAdapter](../src/deeprag/generation/qwen.py)复用 A08 请求、解析和反向映射边界。只有必要指令、问题与装箱证据进入消息。测试只注入 HTTPX MockTransport。每次运行共享一个异步客户端，连接池受并发上限约束，禁止重定向、任意环境代理与隐式重试。每个协程顺序完成本题操作，不同题并行。按原顺序发布，未完成的运行不发布完整结果。
- [调用账本](../src/deeprag/generation/budget.py)在仓库外使用每个运行独立的 SQLite 文件，写事务检查全局预算、并发和滚动 60 秒 RPM/TPM，按最坏用量预留。SQLite 操作放入工作线程，与 HTTP 等待分离。输入顺序、语料、配置、Prompt、映射、版本和清单摘要隔离运行。单次事务同时结算并保存规范化预测与校验摘要，不保存原始响应。恢复核对账本、终态和输出，禁止重复结算。已有成功记录保留，在途未知或缺失用量保留占额并停发。
- [错误码](https://platform.qianwenai.com/docs/api-reference/preparation/error-messages)优先于 HTTP 状态。AllocationQuota.FreeTierOnly 等额度错误立即停派新请求，已发出的请求继续收尾，恢复时仍阻止派发。仅已确认未发送的连接故障或明确零用量的 429/503 允许重试，按秒级 Retry-After 或短随机退避再次核验预算。未知用量不自动重发。仅控制单运行，平台止付开关不可省略。
- [模拟对照](../src/deeprag/experiments/simulate.py)按相同顺序使用 100 条合成排名，固定响应等待 100 毫秒，模拟输入 800、输出 100 Token。总时间含准备、装箱、调度、账本与结果整理，截止到最终文件发布前。单次延迟含模拟传输与解析，吞吐量按本次新增成功数计算，等待时间累计各工作协程的限速等待。完整结果见[进度](PROGRESS.md)。本测试不测真实网络、检索或模型性能。

### 配置与完成校验

- `evaluation.top_k_values` 必须是非空、严格递增的整数列表，每项在 1–1000 内，保留基线所需的 1、3、5、10。非法值在加载时触发 `INVALID_TOP_K_VALUES`。K 大于候选数时仍按实际排名长度取值，指标公式不变。
- `B02-simulation-v3` 完成时需要 `simulation.sqlite`、`output/predictions.jsonl` 和 `output/metrics.json`。账本校验配置、代码、输入和逐次事件。每个样本必须有唯一终态，连同空上下文失败按输入顺序输出。账本先在事务中保存最后一次会话的起始事件偏移、耗时、停止原因及完整指标 SHA-256，再原子发布目录。指标绑定运行、事件和有序预测的摘要。
- 恢复时从已校验的事件和会话记录离线复算，验证完整指标摘要和两份文件的规范字节。若封存后发布中断、整个输出目录不存在，可按原记录重建。已发布目录内有缺失、截断、链接、多余文件或内容不符时，保留原件并阻止复用。已封存运行不再派发请求、结算或评分。旧版模拟账本留作历史证据，按原版本读取，不自动迁移。
