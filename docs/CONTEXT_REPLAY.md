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
"$PY" -m pytest -q -p no:cacheprovider tests/phase5/test_context.py
read -r DN PN DE PE < <("$PY" -c '
import json, sys
with open(sys.argv[1]) as f:
    batches = json.load(f)["batches"]
print(*(batches[b]["checksum"] for b in ("d-natural", "p-natural", "d-equal", "p-equal")))
' "$WORK/evaluation/summary.json")
"$PY" -m deeprag.experiments.context_replay "$DN" "$PN" "$DE" "$PE"
```

读取原四包及冻结 Development 参考。输出到 `$WORK/coverage-v2/`，每批一个逐题 JSON，四组和总计见 `summary.json`。已有 `coverage-v1/` 保持不变。

## 同轨迹复验

- `historical` 按 E6-v2 双跳首块规则复算并与原封存装箱核对。`v1` 复现全局逐句评分，`simulated` 为 v2。三者共用融合前十、1,200 码点和 2,048 输入 Token 上界，规划、早停、桥接及排名固定。输入上界为整条请求的保守估算。没有新回答或实际费用结论。
- [refine](../src/deeprag/generation/context.py) 从原装箱出发，将同块原句按融合排名与原句顺序集中渲染，尝试用省出的标题空间补句。优先补已绑定的桥接来源和缺席目标文档的第 0 句，再按原遗漏顺序尝试其余句。仅前两类放不下时，从尾部尝试替换一条非目标句，保留每个已选块的首条可见句及桥接来源。每题至多换一句，未补入时原样返回。用原装箱器重新生成引用与映射。
- 核对每组 100 题，共 400 题次，399 可配对，D 自然 1 次历史失败。对照[原汇总](RESULTS.md#p5-01-coverage-v1-离线回放)的四组数值，历史装全 341、可补 51，v1 装全 248、补全 13、退化 106。核对 v2 装全数等于历史装全加 `recovered` 减 `degraded`，分组报告变化。`changed` 计可见句集合变化，`swaps` 计发生替换的题次。若退化，检查逐题 `LOCAL_SWAP` 和丢失的标准句。
- 按[证据口径](EVALUATION_PLAN.md)装箱后评分。固定分母完整率和句召回将不可复算项计零并单列，另报可配对完整率。保留率仅对前十命中非空题宏平均。跨跳指标限两跳各有独占标准句的题次，两侧至少各保留一句计成功。

## v1 诊断

`v1_diagnostics` 中 `later_rank` 统计原装全、v1 退化且有新增句的融合排名落后于丢失标准句的题次。正文均长 `mean_body` 和重复标题总码点 `repeated_headers` 按全部退化题次计算。排名倒挂和开销差异只描述共现。

`without` 在相同榜单上逐项关闭已用预算降权（share）、额外属性加分（attributes）和近似句折扣（similarity）。`restored` 计原退化题中重新装全数，`broken` 计 v1 装全后又丢失的题次，`complete` 计全组装全数。各项影响可重叠，不能相加。
