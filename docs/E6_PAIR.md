# Phase 4 E6 与 E6-v2 配对命令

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
