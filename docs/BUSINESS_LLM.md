# Phase 1B · 千问业务生成与费用边界

核查日期为 2026-12-26。负责人选定千问 AI 平台北京地域 `qwen3.8-flash`，替代此前的 Kimi 方案。正式策略对照固定模型与配置。仅允许将来在获批后使用该模型的免费试用额度。本轮授权为零，未读取真实密钥、登录账户、发送样本或调用模型。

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

**B03 未获授权。** 线上入口在解析凭据前拒绝运行。放行前需确认北京模型试用权益、剩余额度、有效期与用尽即停开关，确认自动化使用及数据处理权限、待发送内容、实际账号限额、Token 上界和截止时间，单独批准首题范围及免费额度预算。禁付费、自动切换或静默回退。服务返回、真实延迟与问答效果均未验证。

## B02 实现与复算

- 每次进程启动由 [config.py](../src/deeprag/config.py) 加载三份 YAML。拒绝重复键、别名、自定义标签、未知字段、缺项、非法类型和越界值。配置只含凭据名称。地址与模型不受环境覆盖，服务商、完整 HTTPS 目的地、模型及密钥名须匹配独立白名单。切换模型必须显式匹配价格表，兼容型号仅在模拟中测试。未来获批后按需读取仓库根目录被忽略的 `.env.local` 中的 `RAG_LLM_API_KEY`，优先于同名环境变量，禁止其他密钥回退。
- A09 原检索和 Mock 命令仍限 Smoke、seed 42、零预算。新建时 mode、protocol 的命令行显式值优先，其余来自 YAML。续跑校验封存选项、工作树、配置和来源。原 config_digest 保持不变，另存 effective_config 和 SHA-256。切片进入语料身份，BM25 参数进入索引版本。旧运行使用对应代码和锁文件复算。
- [样本调度](../src/deeprag/experiments/concurrent.py)复用 A09 排名检查、装箱和独占运行锁。[QwenAdapter](../src/deeprag/generation/qwen.py)复用 A08 请求、解析和反向映射边界。只有必要指令、问题与装箱证据进入消息。测试只注入 HTTPX MockTransport。每次运行共享一个异步客户端，连接池受并发上限约束，禁止重定向、环境代理与隐式重试。每个协程顺序完成本题操作，不同题并行。按原顺序发布，未完成的运行不发布完整结果。
- [调用账本](../src/deeprag/generation/budget.py)在仓库外使用每个运行独立的 SQLite 文件，写事务检查全局预算、并发和滚动 60 秒 RPM/TPM，按最坏用量预留。SQLite 操作放入工作线程，与 HTTP 等待分离。输入顺序、语料、配置、Prompt、映射、版本和清单摘要隔离运行。单次事务同时结算并保存规范化预测与校验摘要，不保存原始响应。恢复核对账本、终态和输出，禁止重复结算。已有成功记录保留，在途未知或缺失用量保留占额并停发。
- [错误码](https://platform.qianwenai.com/docs/api-reference/preparation/error-messages)优先于 HTTP 状态。AllocationQuota.FreeTierOnly 等额度错误立即停派新请求，已发出的请求继续收尾，恢复时仍阻止派发。仅已确认未发送的连接故障或明确零用量的 429/503 允许重试，按秒级 Retry-After 或短随机退避再次核验预算。未知用量不自动重发。仅控制单运行，平台止付开关不可省略。
- [模拟对照](../src/deeprag/experiments/simulate.py)按相同顺序使用 100 条合成排名，固定响应等待 100 毫秒，模拟输入 800、输出 100 Token。总时间含准备、装箱、调度、账本与结果整理，截止到最终文件发布前。单次延迟含模拟传输与解析，吞吐量按本次新增成功数计算，等待时间累计各工作协程的限速等待。完整结果见[进度](PROGRESS.md)。本测试不测真实网络、检索或模型性能。

### 配置与完成校验

- `evaluation.top_k_values` 必须是非空、严格递增的整数列表，每项在 1–1000 内，保留基线所需的 1、3、5、10。非法值在加载时触发 `INVALID_TOP_K_VALUES`。K 大于候选数时仍按实际排名长度取值，指标公式不变。
- `B02-simulation-v3` 完成时需要 `simulation.sqlite`、`output/predictions.jsonl` 和 `output/metrics.json`。账本校验配置、代码、输入和逐次事件。每个样本必须有唯一终态，连同空上下文失败按输入顺序输出。账本先在事务中保存最后一次会话的起始事件偏移、耗时、停止原因及完整指标 SHA-256，再原子发布目录。指标绑定运行、事件和有序预测的摘要。
- 恢复时从已校验的事件和会话记录离线复算，验证完整指标摘要和两份文件的规范字节。若封存后发布中断、整个输出目录不存在，可按原记录重建。已发布目录内有缺失、截断、链接、多余文件或内容不符时，保留原件并阻止复用。已封存运行不再派发请求、结算或评分。旧版模拟账本留作历史证据，按原版本读取，不自动迁移。
