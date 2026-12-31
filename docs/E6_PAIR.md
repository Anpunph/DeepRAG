# Phase 4 E6 与 E6-v2 配对交接

依据[评测计划](EVALUATION_PLAN.md#e6-v2-自适应配对)。集成来源为 `main` 上 PR #26 的 `4749ef4` 和 Mixed 的 `56b5027`。云端须使用包含本次改动的获批集成提交，回传实际 HEAD。历史回放和 Mixed Mock 均不能替代 Development 的真实问答配对。

## 1. Linux 离线验收

从仓库根目录运行，使用锁定的 Python 3.12 Linux 环境。需要仓库外可写的临时目录，已核验的官方脚本、许可证和两个分词器。Lite 测试只在临时目录放入合成向量，关闭后以只读模式重新打开。无需历史索引、真实样本或凭据。

```bash
set -euo pipefail
umask 077
unset RAG_LLM_API_KEY EMBEDDING_API_KEY RERANKER_API_KEY
for key in "${!LLM_@}"; do unset "$key"; done
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY="$PWD/.venv/bin/python"
ROOT=/workspace/deeprag-data
git rev-parse HEAD
"$PY" -m pytest -q -rs -p no:cacheprovider --data-root "$ROOT" \
  tests/phase4/test_routing.py tests/phase4/test_mixed_prep.py \
  tests/phase4/test_mixed_linux.py tests/phase4/test_e6_pair.py \
  tests/phase4/test_adaptive.py::test_v2_pair_fallback_fusion_resume_and_score
```

预期 20 项通过、无跳过。包含 [Mixed](MIXED.md) 第 1 步，不需要重复运行。确认双臂自然及等预算 Mock、官方复算、同账本续跑零新增请求、合成库只读复核和预算拒绝。缺官方脚本或分词器须单列未验项。本轮授权止于离线开发，以下步骤留给后续获批节点。

## 2. 资产与上界

[入口](../src/deeprag/experiments/e6_pair.py)限定 Development。按 d-natural、p-natural、d-equal、p-equal 四批串行运行。d 表示 Distractor，p 表示 Pooled。每批固定 100 题，逐题轮换 E6 与 E6-v2 的先后顺序，各自作答。沿用同一版 `bridge-prompt-v2`、每轮深度 50 或 25、RRF 60、前十及 1,200 码点。两档均不借额度。

- 需要 `$ROOT/runs/bm25-v1`、[固定快照和 seed 42 冻结树](MIXED.md#2-授权后在可信端去重)、`$ROOT/upstream/hotpot/{hotpot_evaluate_v1.py,LICENSE.txt}` 和下文的两个固定分词器。只关联 Development 参考信息。
- 需要[历史 Development 三臂批次](RESULTS.md#phase-4-e6-development-三臂对照)两协议自然组的原始 `Bundle.save` 包、独立可信 checksum、对应的 Lite 目录（已有 `flat.db`）和已核实兼容的编码与重排部署版本。历史目录为 `$ROOT/acceptance/p4-dev100/`，本轮未验证资产仍在。只从封存包提取索引版本，不取历史答案。按冻结语料、向量、部署、后端和作用域重算身份，逐行核对原库。若包、数据库、版本证据或免费权益缺失，停止并报告，不重建、不改用 Exact。
- 现有账本根目录 `$ROOT/runs/p303-mock-v1` 需可写，名称沿用历史约定。实际模式由封存包的 `online` 标识。输出在 `$ROOT/acceptance/e6-v2-pairs/`。逐题账本与输出均保留在仓库外。

**整次实验的名义费用上限为 ¥2，覆盖四批共 800 题次。** 按批次和实验臂均分，每批最多 ¥0.50，E6 与 E6-v2 各最多 ¥0.25。命令行 `--arm-fen` 仅接受 1 至 25 的整数，获批额度更低时取低值。不能挪用其他批次或另一臂的余额。重试和续跑沿用原账本，预留不足即停止，可能无法跑完全部题次。不能通过更换运行编号继续消费。

按[原账本](../src/deeprag/multihop/ledger.py)的逐臂上限计算。无重试时四批合计至多 2,400 次 Qwen（规划、桥接、回答各 800 次），向量与重排各 1,600 次，重排 60,000 对。下表仅按每项至多一次安全重试推算未施加总费用限制时的容量，BGE 按非 Pro 免费、Qwen 按历史价格估算，不含建库、Mixed 或其他实验。表中金额只供容量分析，派发仍受上述 ¥2 总限额约束。

| 范围 | Qwen 请求 / Token | BGE 查询请求 / Token | 重排请求 / 对 / Token | 理论名义金额 |
|---|---:|---:|---:|---:|
| 单协议自然一批 | 1,200 / 4,722,400 | 800 / 119,200 | 800 / 40,000 / 20,480,000 | ¥4.96808 |
| 单协议等预算一批 | 1,200 / 4,722,400 | 800 / 119,200 | 800 / 20,000 / 10,240,000 | ¥4.96808 |
| 四批合计 | 4,800 / 18,889,600 | 3,200 / 476,800 | 3,200 / 120,000 / 61,440,000 | ¥19.87232 |

每题每臂的 Qwen 上界为 `2 × (4618 + 4618 + 2570) = 23612` Token。历史同量级粗估约 1,912 次 Qwen、99.3 万 Token、¥1.06，不能视作报价或实付。运行前必须确认实际计价不高于预留费率、BGE 免费权益足够、实付可限制在 ¥2 内。无法确认则不派发。

## 3. 可信端无凭据预检

先完成第 1 步环境设置。根据可信资产清单填写下列非密钥值，两个协议的路径可不同。使用同一已核实部署，`LIMIT_SECONDS` 为单批获准时长，`ARM_FEN` 为单批单臂获准名义上限（最多 25 分）。不同批次额度不同时分别预检，记下各自参数。下文使用 Bash。

```bash
read -rp 'D 历史自然组三臂包绝对路径 ' D_PREVIOUS
read -rp 'D 历史包独立 checksum ' D_SHA
read -rp 'D Lite 目录 ' D_LITE
read -rp 'P 历史自然组三臂包绝对路径 ' P_PREVIOUS
read -rp 'P 历史包独立 checksum ' P_SHA
read -rp 'P Lite 目录 ' P_LITE
read -rp '编码版本 ' ENC_REV
read -rp '重排版本 ' RANK_REV
read -rp '单批时限秒数 ' LIMIT_SECONDS
read -rp '单臂获批限额（1 到 25 分） ' ARM_FEN

e6_pair_batch() {
  local action=$1 batch=$2
  shift 2
  local previous="$D_PREVIOUS" checksum="$D_SHA" lite="$D_LITE"
  if [[ $batch == p-* ]]; then
    previous=$P_PREVIOUS
    checksum=$P_SHA
    lite=$P_LITE
  fi
  "$PY" -m deeprag.experiments.e6_pair "$action" "$batch" \
    --previous "$previous" --checksum "$checksum" --lite "$lite" \
    --encoder "$ROOT/acceptance/p201-1uBAJHD4/tokenizer.json" \
    --scorer "$ROOT/acceptance/p204-tJRCwI9G/tokenizer.json" \
    --embedding-revision "$ENC_REV" --rerank-revision "$RANK_REV" \
    --seconds "$LIMIT_SECONDS" --arm-fen "$ARM_FEN" "$@"
}
for batch in d-natural p-natural d-equal p-equal; do
  e6_pair_batch plan "$batch"
done
```

每批应返回 100 对、独立 binding、逐臂和分服务限额。核对 `nominal_limit_cny` 不超过 0.50，`experiment_limit_cny` 为 2。授权前核对数据和派生查询、完整候选文本、服务主机和模型、计价、账户权益、并发与 RPM/TPM、截止及总额。计划只用于审核，不能直接作为派发授权。

## 4. 仅在逐批获批后运行

每次执行一个获批批次，沿用该批次预检时的函数、路径与参数。由可信运行环境仅向派发进程注入 `RAG_LLM_API_KEY`、`EMBEDDING_API_KEY` 和 `RERANKER_API_KEY`，禁止继承 `LLM_*`。不把密钥写入命令、日志或文件。启动本地库之前程序移出三项凭据，核验绑定后仅恢复给派发端。请勿在预检或评分进程中配置凭据。

```bash
read -rp '本次批准的批次名 ' BATCH
read -rp '该批独立获批 binding ' APPROVED
e6_pair_batch run "$BATCH" --approved-binding "$APPROVED" --confirmed-free-data
```

逐批保管返回的 checksum。单题单臂最多 300 秒，单次最多 60 秒且受剩余时间约束。使用原运行器的首对检查、限流、按题保存和续跑。仅按获批参数恢复相同批次，保持 `p306-e6v2-dev100-<批次>-<序号>` 账本，不换 ID、不删除记录、不重复执行已封存批次。派发或用量不明须停发核账，不能把未完成批次当成零分批次发布。

## 5. 四批封存后离线分析

回到无凭据环境，按固定顺序输入四份独立保管的 checksum。无需重新加载向量库。

```bash
read -rp 'd-natural checksum ' DN
read -rp 'p-natural checksum ' PN
read -rp 'd-equal checksum ' DE
read -rp 'p-equal checksum ' PE
"$PY" -m deeprag.experiments.e6_pair score "$DN" "$PN" "$DE" "$PE"
```

- 四批同一冻结 100 题、同版本、同协议两档同索引。先验四包再关联标签。八臂均保留 100 题，已结算的技术失败计零，未知轮数单列。任一官方 12 项与逐题复算超出容差则停止发布。
- `evaluation/summary.json` 的 `batches` 分协议、分档报告 E6-v2 减 E6 的 Joint F1 差值和 95% 区间（按题 Bootstrap 10,000 次，seed 42），主看自然组。另报 CER@10、装箱补全与退化、规划跳过、桥接回退、轮数、停止原因、P50/P95、费用差。标题与正文早停漏证以对应早停次数为分母。跳过规划的题不进入计划有效率分母。
- `multi_to_single_miss` 仅检查原 E6 多轮路线装全、E6-v2 改单轮路线后的漏证。它是人工复核线索，HotpotQA 无最短路线标签。真实错路由需独立审核的 Mixed。四批 `usage` 汇总请求、Token、重排对、重试、失败与名义费用。未核账时实付为 null。
- 四份逐题报告留在 `evaluation/<批次>.json`。只交回实际提交、分母、脱敏汇总和必要的异常码。Final 继续封存。
