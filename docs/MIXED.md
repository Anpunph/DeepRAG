# Phase 4 Mixed 操作命令

在仓库根目录的 Linux Bash 中设置运行环境。已冻结的 Mixed v1 直接使用第 5 节，离线测试见第 1 节。

```bash
set -euo pipefail
unset RAG_LLM_API_KEY EMBEDDING_API_KEY RERANKER_API_KEY
for key in "${!LLM_@}"; do unset "$key"; done
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY="$PWD/.venv/bin/python"
ROOT=/workspace/deeprag-data
WORK="$ROOT/acceptance/mixed-v1"
umask 077
git rev-parse HEAD
```

## 1. 无凭据 Linux 验收

```bash
"$PY" -m pytest -q -rs -p no:cacheprovider --data-root "$ROOT" \
  tests/phase4/test_mixed_linux.py \
  tests/phase4/test_e6_pair.py::test_four_batches_use_runner_quotas \
  tests/phase4/test_adaptive.py::test_scope_and_live_admission_before_any_request
```

## 2. 跨集合去重

```bash
mkdir -p "$WORK"
"$PY" -m deeprag.data.mixed_freeze check "$ROOT"
```

## 3. 生成盲审表、冻结与校验

```bash
REVIEW="$WORK/review.json"
TARGET="$WORK/frozen"
"$PY" -m deeprag.data.mixed_freeze review "$REVIEW"
```

填写 `reviewers` 和 `decisions` 后冻结。下文 `MANIFEST` 和 `VISIBLE` 分别取 `freeze` 返回的 `manifest_digest` 和 `visible_digest`。

```bash
"$PY" -m deeprag.data.mixed_freeze freeze "$ROOT" "$REVIEW" "$TARGET"
"$PY" -m deeprag.data.mixed_freeze verify "$TARGET" "$MANIFEST"
```

## 4. 运行 Mock 并读取结果

用第 3 步的 `visible.json` 和 `visible_digest` 分别运行三臂和双臂 Mock。

```bash
cp -n "$TARGET/visible.json" "$WORK/visible.json"
PYTHONPATH="$PYTHONPATH:$PWD/tests/phase3:$PWD/tests/phase4" "$PY" - \
  "$WORK/visible.json" "$VISIBLE" "$WORK" <<'PY'
import asyncio, sys
from pathlib import Path
from deeprag.data.mixed_freeze import load_inputs
from deeprag.experiments.mixed import mock_bundle
from test_mixed_linux import mock_transport

visible, checksum, output = sys.argv[1:]
inputs = load_inputs(Path(visible), checksum)
for comparison in ("adaptive_natural", "e6_v2_natural"):
    path = Path(output) / (comparison + ".json")
    if path.exists():
        continue
    bundle = asyncio.run(mock_bundle(inputs, "mixed-v1-" + comparison, comparison, mock_transport()))
    bundle.save(path)
    print(comparison, bundle.checksum)
PY
```

按三臂、双臂的顺序传入对应结果包的 `checksum`。

```bash
score_mixed() {
  local comparison=$1 checksum=$2
  "$PY" -m deeprag.experiments.mixed "$TARGET" "$MANIFEST" \
    "$WORK/$comparison.json" "$checksum" "$WORK/$comparison-report.json"
}
score_mixed adaptive_natural "$THREE_ARM_SHA"
score_mixed e6_v2_natural "$PAIR_SHA"
```

## 5. Frozen Mixed v1 真实评测

沿用运行环境的编码版本 `ENC_REV`、重排版本 `RANK_REV` 和每批时限 `LIMIT_SECONDS`。建库和推理从 `$WORK/frozen/visible.json` 取数据。

```bash
LIVE="$WORK/live"
mixed_live() { "$PY" -m deeprag.experiments.mixed_live "$@"; }
encoder_args=(--encoder "$ROOT/acceptance/p201-1uBAJHD4/tokenizer.json"
              --embedding-revision "$ENC_REV" --rerank-revision "$RANK_REV")
batch_args=("${encoder_args[@]}" --scorer "$ROOT/acceptance/p204-tJRCwI9G/tokenizer.json"
            --seconds "$LIMIT_SECONDS")
mixed_live plan-index "${encoder_args[@]}"
```

在注入 `EMBEDDING_API_KEY` 的环境中建库或续建。已结算的文档向量从本批缓存读取。两批共用 `$LIVE/flat.db`，建库用量见 `$LIVE/index.json`。

```bash
mixed_live index "${encoder_args[@]}" --confirmed-free-data
```

无凭据预检两批。将两次输出的 `binding` 分别用于 `THREE_BINDING` 和 `PAIR_BINDING`。

```bash
(
  unset RAG_LLM_API_KEY EMBEDDING_API_KEY RERANKER_API_KEY
  mixed_live plan adaptive_natural "${batch_args[@]}"
  mixed_live plan e6_v2_natural "${batch_args[@]}"
)
```

在注入 `RAG_LLM_API_KEY`、`EMBEDDING_API_KEY` 和 `RERANKER_API_KEY` 的环境中运行。中断时只重跑未封存批次的原命令。两次输出的 `checksum` 分别用于 `THREE_SHA` 和 `PAIR_SHA`。

```bash
mixed_live run adaptive_natural "${batch_args[@]}" --approved-binding "$THREE_BINDING" --confirmed-free-data
mixed_live run e6_v2_natural "${batch_args[@]}" --approved-binding "$PAIR_BINDING" --confirmed-free-data
```

在持有 `$WORK/frozen/` 的评分端离线读取 `$LIVE/adaptive_natural.json` 和 `$LIVE/e6_v2_natural.json`。逐组报告与汇总写入 `$LIVE/evaluation/`。

```bash
unset RAG_LLM_API_KEY EMBEDDING_API_KEY RERANKER_API_KEY
mixed_live score "$THREE_SHA" "$PAIR_SHA"
"$PY" -m json.tool "$LIVE/evaluation/summary.json"
```
