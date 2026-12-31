# Phase 4 Mixed 操作命令

在仓库根目录的 Linux Bash 中设置运行环境。

```bash
set -euo pipefail
unset RAG_LLM_API_KEY EMBEDDING_API_KEY RERANKER_API_KEY
for key in "${!LLM_@}"; do unset "$key"; done
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY="$PWD/.venv/bin/python"
git rev-parse HEAD
```

## 1. 无凭据 Linux 验收

```bash
"$PY" -m pytest -q -rs -p no:cacheprovider tests/phase4/test_routing.py \
  tests/phase4/test_mixed_prep.py tests/phase4/test_mixed_linux.py
```

## 2. 跨集合去重

```bash
ROOT=/workspace/deeprag-data
WORK="$ROOT/acceptance/mixed-v1"
umask 077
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
