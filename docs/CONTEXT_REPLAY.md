# P5-01 · Development 上下文回放

## 云端命令

在含本轮代码的 Linux 工作树根目录执行。沿用 [E6 配对](E6_PAIR.md)的四个原始封存摘要，顺序为 d-natural、p-natural、d-equal、p-equal。可从原评分汇总的 `batches[批次名].checksum` 读取。

```bash
set -euo pipefail
umask 077
unset RAG_LLM_API_KEY EMBEDDING_API_KEY RERANKER_API_KEY
for key in "${!LLM_@}"; do unset "$key"; done
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
PY="$PWD/.venv/bin/python"
WORK=/workspace/deeprag-data/acceptance/e6-v2-pairs
git rev-parse HEAD
"$PY" -m pytest -q -p no:cacheprovider tests/phase5/test_context.py \
  tests/phase4/test_e6_pair.py::test_development_refs_verify_answers_against_pinned_manifest
read -r DN PN DE PE < <("$PY" -c '
import json, sys
with open(sys.argv[1]) as f:
    batches = json.load(f)["batches"]
print(*(batches[b]["checksum"] for b in ("d-natural", "p-natural", "d-equal", "p-equal")))
' "$WORK/evaluation/summary.json")
"$PY" -m deeprag.experiments.context_replay "$DN" "$PN" "$DE" "$PE"
```

读取原四包及同一冻结清单下的 `private/Development/evaluation.json` 和 `visible/Development/documents.json`。新输出在 `$WORK/coverage-v2-diagnostics/`，每批一个逐题 JSON，四组和总计见 `summary.json`。原 `evaluation/`、`coverage-v1/`、`coverage-v2/` 保留。

四个原始运行包可直接复用，评分时才关联原文。旧版单题合成评分包若只保存标题和句号，缺少 `support` 时新版评分会报告 `NO_REFERENCE`。历史归档沿用原版本和口径。

在原 v2 逐题结果所在机器对比封存摘要、题序、不可复算状态、引文映射、跳过记录和双预算消耗。只打印汇总，预期各组 `decision_diffs` 为零。

```bash
"$PY" - "$WORK" <<'PY'
import json, sys
from pathlib import Path
work = Path(sys.argv[1])
old, new = work / "coverage-v2", work / "coverage-v2-diagnostics"
def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text())
def decision(row):
    v2 = row.get("simulated", {})
    return (row.get("unavailable"), row.get("mapping"), row.get("skipped"),
            v2.get("used"), v2.get("input_bound"))
archive = read(old, "summary")["batches"]
for name, batch in read(new, "summary")["batches"].items():
    left, right = read(old, name), read(new, name)
    assert archive[name]["checksum"] == batch["checksum"]
    assert [r["sample_id"] for r in left] == [r["sample_id"] for r in right]
    print(name, "decision_diffs", sum(decision(a) != decision(b) for a, b in zip(left, right)))
PY
```

## 同轨迹复验

- `historical` 按 E6-v2 双跳首块规则复算并与原封存装箱核对。`v1` 复现全局逐句评分，`simulated` 为 v2。三者共用融合前十、1,200 码点和 2,048 输入 Token 上界，规划、早停、桥接及排名固定。输入上界为整条请求的保守估算。没有新回答或实际费用结论。
- [refine](../src/deeprag/generation/context.py) 从原装箱出发，将同块原句按融合排名与原句顺序集中渲染，尝试用省出的标题空间补句。优先补已绑定的桥接来源和缺席目标文档的第 0 句，再按原遗漏顺序尝试其余句。仅前两类放不下时，从尾部尝试替换一条非目标句，保留每个已选块的首条可见句及桥接来源。每题至多换一句，未补入时原样返回。用原装箱器重新生成引用与映射。
- 核对每组 100 题，共 400 题次，399 可配对，D 自然 1 次历史失败。[原口径](RESULTS.md#p5-01-coverage-v2-复验与结论)下历史、v1、v2 装全 341、248、341 次，历史漏装 51 次，v2 新增 28 句、替换 0 次。新口径按题内原始文档的标题和完整有序原句确定版本，用文档 ID 和原句号匹配，校验原文和引用来源。官方 Hotpot 导出格式不变。`version_collision_rows` 计前十有同标题同句号异版本的题次，可能同时命中正确版本。分组核对实际分数变化，不预设仍有 51 次漏装。
- v2 装全数应等于历史装全加 `recovered` 减 `degraded`。`changed` 计可见句集合变化，`swaps` 计成功替换题次。
- 按[证据口径](EVALUATION_PLAN.md)装箱后评分。固定分母完整率和句召回将不可复算项计零并单列，另报可配对完整率。保留率仅对前十命中非空题宏平均。跨跳指标限两跳各有独占标准句的题次，两侧至少各保留一句计成功。

## v2 替换与历史漏装诊断

- `repairs` 对全部配对题统计原装箱因预算跳过的候选。按实际处理时点分为桥接来源、缺席目标首句、普通句（`candidates`）。`protected` 和 `removable` 按原可见句计，首句、桥接和目标保护原因可重叠。直接补入受阻见 `direct_limits`，先判码点 `BUDGET`，再判 `TOKEN_BOUND`。逐题 `trials` 记录实际尝试的尾句和结果。`attempted_rows` 计尝试题次，`attempts` 计尝试次数，失败原因见 `swap_limits`。`outcomes` 区分直接补入、无替换资格、已用替换机会、无可移除句、尝试均超限和成功替换。
- `missed_rows` 仅含前十找全而历史未装全的题次，`gold_fits` 计仅放全部标准句能满足双预算的题次。`historical_limits`、`missed_kinds`、`missed_outcomes` 按这批题的漏句数 `missed_lines` 统计。逐题 `historical.lost` 可核查融合首现排名、历史漏因、资格和实际处理结果。
- `opportunities` 在选句结束后逐条检查漏句。按 v2 合并标题，固定原装箱，先试直接补入（`append`），再枚举移除一条非标准句的可行组合（`fitting_tails`）。有未保护选项时按原装箱时的替换资格（`initial_eligible`）分 `eligible` 与 `ineligible`，其余区分仅移除保护句可行、预算仍超限、无非标准句及空句。实际执行中先补入桥接句可能使目标文档首句失去资格，见 `trials` 的 `kind` 和 `outcome`。
- `single_gap_rows` 单列恰缺一句的题次。独立试算不模拟先前补句或替换次数的消耗，多条漏句的机会不能相加推算整题补全或问答收益。

## v1 诊断

`v1_diagnostics` 中 `later_rank` 统计原装全、v1 退化且有新增句的融合排名落后于丢失标准句的题次。正文均长 `mean_body` 和重复标题总码点 `repeated_headers` 按全部退化题次计算。排名倒挂和开销差异只描述共现。

`without` 在相同榜单上逐项关闭已用预算降权（share）、额外属性加分（attributes）和近似句折扣（similarity）。`restored` 计原退化题中重新装全数，`broken` 计 v1 装全后又丢失的题次，`complete` 计全组装全数。各项影响可重叠，不能相加。
