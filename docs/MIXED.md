# Phase 4 独立 Mixed 交接

集成基线为 PR #26 合并点 `4749ef4` 和 Mixed `56b5027`。云端需取得**包含本轮改动**的获批集成提交，在仓库根目录记录 `git rev-parse HEAD`。四类共 8 题、13 篇合成文档用于流程验证，不能代表真实路由质量。与 [HotpotQA 配对](E6_PAIR.md)分开报告。

## 1. 无凭据 Linux 验收

使用已有的 Python 3.12 锁定环境，离线执行。所有命令在同一 Bash 会话中运行。不要加载密钥文件。仅缺依赖且具备安装许可时按 README 同步锁定环境。

```bash
set -euo pipefail
unset RAG_LLM_API_KEY EMBEDDING_API_KEY RERANKER_API_KEY
for key in "${!LLM_@}"; do unset "$key"; done
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY="$PWD/.venv/bin/python"
git rev-parse HEAD
"$PY" -m pytest -q -rs -p no:cacheprovider tests/phase4/test_routing.py \
  tests/phase4/test_mixed_prep.py tests/phase4/test_mixed_linux.py
```

预期 13 项通过且无跳过。Linux 集成依赖 `fcntl` 和支持管道的 `select`，临时目录须在仓库外。8 题的 `adaptive_natural` 三臂 Mock 有 24 条记录，`e6_v2_natural` 双臂有 16 条。按 ID 对齐，两版 E6 各有两道转换题零轮，E6-v2 另有两道单实体题跳过规划。模拟规划器固定返回 simple，仅验证连接、守卫和离线回读。无需官方脚本、历史索引或付费服务。

## 2. 授权后在可信端去重

需仓库外已有的固定 HotpotQA validation 分片、同目录 `source.json`、原 seed 42 的 manifest-v2 完整冻结树及仓库内 `policies/quarantine-v1.json`。不下载、不重建。默认根目录如下。

```bash
ROOT=/workspace/deeprag-data
WORK="$ROOT/acceptance/mixed-v1"
umask 077
mkdir -p "$WORK"
"$PY" -m deeprag.data.mixed_freeze check "$ROOT"
```

可信构建端按原政策核验快照、资格、划分和整棵冻结树。仅用 Smoke、Development、Final 的 ID 与题面做[无标签比对](EVALUATION_PLAN.md#11-精确重复与近重复分组)，排除 Reserve 和隔离记录。沿用 `group-v1` 的规范化、精确匹配、5-gram Jaccard ≥ 0.85 和传递分组。只返回聚合数量与源清单摘要，不导出外部 ID、题面、归属或标签。

本版预期 mixed=8，compared=620。exact、near_only 为跨集合直接匹配对数，affected 为非单例分量中的 Mixed 题数（含内部重复），须为 0。重叠、资产缺失或版本不一致时停止，不自动删题或用 Final 内容反推改题。

## 3. 人工盲审与冻结

```bash
REVIEW="$WORK/review.json"
TARGET="$WORK/frozen"
"$PY" -m deeprag.data.mixed_freeze review "$REVIEW"
```

模板只新建，不覆盖。仅向审核人提供该文件，不提供预置合成标签或运行结果。保持 visible、sample_id 不变，按 ID 对照问题和文档。填实际独立审核人数 reviewers（正整数，单人时披露偏差），每题限一项。使用 UTF-8 JSON。

- task 填 transform、fact、comparison 或 bridge。reason 写判定依据，不能空白。
- approved 表示已判定。shortest 填 [首选路线, 实际检索轮数]，equivalents 填其他可接受组合的数组。组合取 `["direct",0]`、`["single",1]`、`["multi",1]`、`["multi",2]`。按[预定口径](EVALUATION_PLAN.md#5-两套独立挑战集与可靠性)审核，不从实测结果补标签。
- facts 填形如 `[["标题",0]]` 的必要证据，按原文零基句子索引。问答题 answer 填非空参考答案。转换题按原输入大写规则，facts 留空数组、answer 留 null。
- unresolved 表示人工审核后仍未决。保留 task、reason，shortest 和 answer 均为 null，facts 和 equivalents 为空数组。pending、rejected、缺题或重复记录均阻止发布。

**仅在人工审核完成并获准冻结后**运行。程序重新执行真实去重，不接受外部传入的通过标志。Linux 目标文件系统须支持原子无覆盖重命名。

```bash
"$PY" -m deeprag.data.mixed_freeze freeze "$ROOT" "$REVIEW" "$TARGET"
# 分别从可信发布输出另存两个摘要，不从待验证目录反查。
read -rp 'manifest_digest: ' MANIFEST
read -rp 'visible_digest: ' VISIBLE
"$PY" -m deeprag.data.mixed_freeze verify "$TARGET" "$MANIFEST"
```

预期输出 published 或一致复用 reused，n=8，未决数与审批表一致，verify 返回 verified=true。冻结目录含 visible.json、private.json、manifest.json。推理侧仅投放 visible.json 和独立保存的 visible_digest，私有文件、反查信息及评分结果保留在可信端。重复执行不覆盖冲突文件。

## 4. 接入与结果回读

以下为获准后对冻结投影做的离线 Mock 验收。只在 Linux 使用临时 Exact 合成索引和第 1 步的[模拟响应](../tests/phase4/test_mixed_linux.py)，不接入外部服务。推理侧只提供独立的 visible.json 副本。确认默认账本根目录 `/workspace/deeprag-data/runs/p303-mock-v1` 可写，每个新批次使用独立 RUN，同参数续跑保留原账本和 RUN。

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
        raise SystemExit("已有结果，请核对并单独续跑未完成的批次")
    bundle = asyncio.run(mock_bundle(inputs, "mixed-v1-" + comparison, comparison, mock_transport()))
    bundle.save(path)
    print(comparison, bundle.checksum)
PY
```

两个批次分别保管控制台返回的摘要。单测临时包不会留存。在可信评分端分别读取两份 Mock 包。

```bash
for comparison in adaptive_natural e6_v2_natural; do
  read -rp "$comparison checksum " CHECKSUM
  "$PY" -m deeprag.experiments.mixed "$TARGET" "$MANIFEST" \
    "$WORK/$comparison.json" "$CHECKSUM" "$WORK/$comparison-report.json"
done
```

控制台打印各臂汇总与双臂配对结果。报告文件含摘要、逐题与分题型结果。每批须同题、同域、同索引，不跨批借用 E6 回答。双臂 `paired` 统计 E6-v2 减 E6 的可接受路径命中率差和按题 Bootstrap 区间。按已判定题计算命中，技术失败计入分母，未知轮数不作零轮。未决保留实际行为与用量，不进入路径和质量分母。

追加命中以已判定需证据、实际完成第二轮且首轮重排前十缺证据的题为分母，第二轮前十新增至少一句必要证据为命中。问答 EM/F1 复用本地归一化诊断，缺答记零。转换精确匹配单列。服务请求、Token、重排对数和名义费用含失败与未决题，Mock 数值不代表实付。零分母的比例为 null。

**真实评测仍被阻止。** 现有 Mixed 入口在 preflight 拒绝真实部署，评分也仅接收 mock。当前没有可执行的真实派发命令。后续需独立批准真实入口、数据范围、服务、价格和硬上限，再在云端按获批版本执行。不得改协议冒充 HotpotQA 或重用历史授权。只交回提交号、各项分母、脱敏汇总和必要错误码。
