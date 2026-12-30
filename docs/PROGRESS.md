# 当前进度

Phase 0–3 及 Phase 4 E6 工程与三臂对照已合并。本分支基于 [PR #21](https://github.com/Anpunph/DeepRAG/pull/21) 合并点 `094e602`。原 E5 与 E6 保持冻结。

- **E5-v2 专项**　[原问回退融合](RESULTS.md#e5-v2-原问回退融合)已实现。沿用 Phase 3 已发布消融，回放 Phase 4 Development 395 份有效 E5 轨迹，另保留 5 次失败。自然组 D/P 装箱完整率分别提高 6/2 点，等预算提高 3/3 点，CER@10 不变。22 项相关测试通过。无真实调用，问答效果未测。

- **历史实测**　[Smoke](RESULTS.md#phase-4-e6-双协议真实-smoke) 120 题次，[Development](RESULTS.md#phase-4-e6-development-三臂对照) 双协议自然与等预算共 1,200 题次。官方 12 项与逐题复算一致。自然组无技术失败，等预算 1 次 503 和 8 次超时均计零、冻结占额且未重发。含恢复共 4,949.5 秒，Qwen 名义上界 ¥1.2366756，实付未核账。
- **结论**　自然组 E6 对 E5 少 32.6% 检索轮数，Qwen Token 仅少 0.2%。Distractor、Pooled 的 Joint F1 分别下降 6.45、8.47 点，95% 配对区间均低于零。等预算分别下降 4.77、0.57 点，区间跨零。四组点估计均低于 E4。标题可见仍会漏证。
- **下一步**　人工审核，[E5-v2 真实配对](EVALUATION_PLAN.md#e5-v2-固定两跳配对)待另行授权。独立路由混合集留待下一批，A3 按既有协议安排。Phase 4 尚未全部验收，未进入 Phase 5，Final 保持封存。两批资产在仓库外 `/workspace/deeprag-data/acceptance/` 下的 `p4-smoke20/` 和 `p4-dev100/`。
