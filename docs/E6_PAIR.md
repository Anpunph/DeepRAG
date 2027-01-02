# Development 配对命令

在仓库根目录的 Linux Bash 中设置运行环境。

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
```

## 1. Linux 离线验收

这组测试包含 [Mixed 离线测试](MIXED.md#1-无凭据-linux-验收)。

```bash
"$PY" -m pytest -q -rs -p no:cacheprovider --data-root "$ROOT" \
  tests/phase4/test_routing.py tests/phase4/test_mixed_prep.py \
  tests/phase4/test_mixed_linux.py tests/phase4/test_e6_pair.py \
  tests/phase4/test_adaptive.py::test_v2_pair_fallback_fusion_resume_and_score
```

## 2. 预检和运行

`D_LITE`、`P_LITE` 指向已有 `flat.db` 所在目录。沿用运行环境的编码版本 `ENC_REV`、重排版本 `RANK_REV` 和时限 `LIMIT_SECONDS`。

```bash
e6_pair_batch() {
  local action=$1 batch=$2 lite
  shift 2
  if [[ $batch == p-* ]]; then lite=$P_LITE; else lite=$D_LITE; fi
  "$PY" -m deeprag.experiments.e6_pair "$action" "$batch" \
    --lite "$lite" \
    --encoder "$ROOT/acceptance/p201-1uBAJHD4/tokenizer.json" \
    --scorer "$ROOT/acceptance/p204-tJRCwI9G/tokenizer.json" \
    --embedding-revision "$ENC_REV" --rerank-revision "$RANK_REV" \
    --seconds "$LIMIT_SECONDS" "$@"
}

for batch in d-natural p-natural d-equal p-equal; do
  e6_pair_batch plan "$batch"
done
```

在注入服务凭据的运行环境中执行或续跑 `BATCH` 指定的一批。`APPROVED` 取该批的授权绑定，`--confirmed-free-data` 传递原 `experiment()` 的 `data_and_free_limits_confirmed`。

```bash
e6_pair_batch run "$BATCH" --approved-binding "$APPROVED" --confirmed-free-data
```

## 3. 离线评分

按 d-natural、p-natural、d-equal、p-equal 顺序传入四批输出的 `checksum`。

```bash
"$PY" -m deeprag.experiments.e6_pair score "$DN" "$PN" "$DE" "$PE"
```

结果包在 `$ROOT/acceptance/e6-v2-pairs/<批次名>.json`，评分汇总在同一目录下的 `evaluation/summary.json`。

## 4. E7 四批配对

使用页首的 Linux Bash 环境。以下离线验收用合成题和 MockTransport，`--data-root` 提供固定版本的 HotpotQA 官方脚本。无需模型凭据或建库。

```bash
"$PY" -m pytest -q -rs -p no:cacheprovider --data-root "$ROOT" \
  tests/phase5/test_e7_pair.py tests/phase5/test_feedback.py \
  tests/phase4/test_adaptive.py::test_v2_pair_fallback_fusion_resume_and_score \
  tests/phase4/test_e6_pair.py::test_four_batches_use_runner_quotas
```

该组覆盖原生文件锁、隔离 BM25、四批封存及官方复算、首对样本失败与补检中断续跑、等预算满池和旧配对回归。检索使用 Exact，已有 Lite 集合和分词器由下面的 `plan` 只读核对。

### 预检与后续运行

沿用第 2 节的资产路径、部署版本与时限变量。选择 `--e7` 后对照臂为 E6-v2。预检输出各批的 `binding` 和预算。

```bash
e7_pair_batch() {
  local action=$1 batch=$2 lite
  shift 2
  if [[ $batch == p-* ]]; then lite=$P_LITE; else lite=$D_LITE; fi
  "$PY" -m deeprag.experiments.e6_pair --e7 "$action" "$batch" \
    --lite "$lite" \
    --encoder "$ROOT/acceptance/p201-1uBAJHD4/tokenizer.json" \
    --scorer "$ROOT/acceptance/p204-tJRCwI9G/tokenizer.json" \
    --embedding-revision "$ENC_REV" --rerank-revision "$RANK_REV" \
    --seconds "$LIMIT_SECONDS" "$@"
}
for batch in d-natural p-natural d-equal p-equal; do
  e7_pair_batch plan "$batch"
done
```

后续在获批的服务环境中运行或续跑指定批次，`APPROVED` 使用该批的授权绑定。

```bash
e7_pair_batch run "$BATCH" --approved-binding "$APPROVED" --confirmed-free-data
```

### 封存后离线评分与复算

回到页首的无凭据环境。按 d-natural、p-natural、d-equal、p-equal 传入四个结果包的 `checksum`。`score` 发布逐题报告与汇总，`replay` 从原包复算并比对，不覆盖产物。

```bash
"$PY" -m deeprag.experiments.e6_pair --e7 score "$DN" "$PN" "$DE" "$PE"
"$PY" -m deeprag.experiments.e6_pair --e7 replay "$DN" "$PN" "$DE" "$PE"
```

结果包在 `$ROOT/acceptance/e7-pairs/<批次名>.json`，汇总在同一目录下的 `evaluation/summary.json`。

## 5. E7 小样本评审复验

[复验入口](../src/deeprag/experiments/review_probe.py)使用 [94fea2a 的 d-natural 封存包](RESULTS.md#p5-05-e7-development-正式配对)及对应的历史 SQLite 账本。按页首 Linux 环境运行离线预检。程序核对封存校验值、账本绑定和入模映射，从原轨迹重算装箱，读取当时的规划或回答。无需 Lite、向量、重排或评测标签。

```bash
"$PY" -m pytest -q -rs -p no:cacheprovider --data-root "$ROOT" \
  tests/phase5/test_assessment.py::test_detail_cannot_veto_a_check_or_supply_missing_support \
  tests/phase5/test_verification.py::test_single_value_binds_original_and_rejects_expanded_claims \
  tests/phase5/test_verification.py::test_unspaced_compound_answer_still_requires_full_coverage \
  tests/phase5/test_verification.py::test_partial_answer_keeps_only_unsupported_claim_in_gaps \
  tests/phase5/test_verification.py::test_direct_counterevidence_and_conflicting_sources_are_distinct \
  tests/phase5/test_feedback.py::test_third_round_before_or_after_answer \
  tests/phase5/test_feedback.py::test_repeated_full_evidence_fits_without_losing_gap_links \
  tests/phase5/test_e7_pair.py::test_review_schema_error_survives_projection_resume_and_scoring \
  tests/phase5/test_e7_pair.py::test_verification_projection_keeps_only_controlled_schema_errors \
  tests/phase5/test_e7_pair.py::test_review_probe_reuses_only_original_judgment_inputs
"$PY" -m deeprag.experiments.review_probe plan
```

[第三轮](RESULTS.md#p5-05-e7-第三轮评审复验)已完成。`plan` 输出 `run=e7-review-94fea2a-r3`、13 次初判、7 次验答和绑定。`run` 在注入 `RAG_LLM_API_KEY` 的环境中使用获批绑定 `APPROVED`。使用独立账本 `$ROOT/runs/p303-mock-v1/e7-review-94fea2a-r3/`，已结算的操作复用原回执。已结算的内容过滤记为样本技术失败 `SERVICE_REFUSAL`，其余样本继续。

```bash
"$PY" -m deeprag.experiments.review_probe run \
  --approved-binding "$APPROVED" --confirmed-free-data
```

`outcomes` 按阶段、历史错误或成功、复验错误或判断汇总。`usage` 含实际请求、Token 和名义费用计量单位，`nominal_cny` 以元计。选样、上界及解释见[复验方案](EVALUATION_PLAN.md#e7-评审专项复验)。
