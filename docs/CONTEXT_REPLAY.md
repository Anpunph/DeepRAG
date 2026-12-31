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

读取原四包及冻结 Development 参考。输出到 `$WORK/coverage-v1/`，每批一个逐题 JSON，四组和总计见 `summary.json`。复用原发布函数，已有目录不会覆盖。

## 策略与边界

[govern](../src/deeprag/generation/context.py) 接收冻结融合前十、逐跳查询与排名来源，以及可选的规划主体和桥接绑定。仅在前十内优先保留成功绑定的来源句。共享候选按查询词重合和跳内排名归到最相关的一跳。其余句结合融合排名、目标标题、首句和查询属性词排序，优先补入未覆盖属性。已用码点相对均分预算越多，该主体或跳的后续优先级越低。配额可借用，放不下的句子不占额。

按文档和原句编号合并重叠窗口，折叠同文档重复正文。属性覆盖和近似句降权按目标主体分开计算，未命中目标标题的句子按跳分组。每次装入后只更新同组待选句的最大词集 Jaccard 相似度。不同主体的相同属性句可同时保留，重复行统计仅反映文本重合。

E7 可在融合后调用该函数，A6 可直接用同一榜单调用 `offline.pack(item, hits, fits=context.fits)`。历史 E6-v2 仍按原双跳首块规则复算，和 A6 分开。

## 验收与读数

- 每组 100 题，共 400 题次。按[历史实测](RESULTS.md#e6-v2-development-真实配对)预计可配对 399 次，D 自然 1 次历史失败。历史装全 341 次，前十找全但漏装 51 次。核对四包摘要、样本范围及旧装箱全文、映射与统计的复算摘要。差异单列，保留失败和缺失路径。
- 同一融合前十、1,200 码点及 2,048 输入 Token 上界。逐题核对原句映射、跳别开销及遗漏。输入上界为整条请求的保守估算，利用率按实际上下文码点计算。重复数按正文统一大小写和空白后多出的行数计算。
- 按[证据口径](EVALUATION_PLAN.md)在装箱后计算。固定分母完整率和句召回将不可复算项计零并单列，另报可配对完整率。保留率仅对前十命中非空的题宏平均。补全率分母为历史前十找全却漏装的题次，退化率分母为历史装全题次。核对新装全数等于旧装全数加补全减退化，按组报告正负变化。
- `per_hop` 统计各跳前十与融合前十共有的标准句在装箱前后的数量。`across_n` 限两跳各有独占标准句的题次，`across` 要求两侧至少各保留一句。它衡量检索来源覆盖，无法判定真实推理路径。前十外缺证单列，历史 BUDGET 合并两类上限，新策略另列 TOKEN_BOUND、EMPTY 和 DUPLICATE。
- `historical` 复用已封存装箱，`simulated` 仅模拟替换末端装箱。规划、早停、桥接、检索及融合均固定。没有新回答、问答质量或实际费用结论。
