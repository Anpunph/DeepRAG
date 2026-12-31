"""No live services, data assets or index creation."""
import sys
from types import SimpleNamespace

import pytest

from deeprag.data.contracts import DataError, digest
from deeprag.evaluation.e6_pair import summarize, usage
from deeprag.experiments.e6_pair import (
    BATCHES, _arm_nominal, _cases, _check_batch, _run_id, _versions, batch_budget,
)
from deeprag.generation.budget import UNITS


def test_diagnostics_separate_early_stops_unknown_work_and_regressions():
    def row(key, route, packed, reason="", skip=False):
        return dict(sample_id=key, failure=None if route else "TIMEOUT", route=route,
                    completed=2 if reason == "BRIDGE_FALLBACK" else 1 if route else 0,
                    stop="done", first_progress=reason, route_reason="SINGLE_LOOKUP" if skip else None,
                    metrics=dict(packed=packed))

    def arm(rows, cost):
        return dict(rows=rows, nominal_cny=cost, official=dict(metrics=dict(joint_f1=.25)),
                    n=len(rows), technical_failures=1, retries=1, cache_hits=0,
                    costs=dict(llm=dict(requests=4, nominal=int(cost * UNITS)), embedding={}, reranker={}))

    old = arm([row("a", "multi", 0, "TARGET_TITLE_VISIBLE"), row("b", "multi", 1),
               row("c", "multi", 1), row("d", None, 0)], .4)
    new = arm([row("a", "multi", 1, "BRIDGE_FALLBACK"), row("b", "single", 0, skip=True),
               row("c", "multi", 0, "BOTH_ATTRIBUTES_VISIBLE"), row("d", None, 0)], .3)
    report = dict(arms=dict(e6_natural=old, e6_v2_natural=new), paired=dict(n=4))
    result = summarize(report)
    assert result["packing_gains"] == dict(count=1, n=2, rate=.5)
    assert result["packing_losses"] == dict(count=2, n=2, rate=1)
    assert result["multi_to_single_miss"] == dict(count=1, n=1, rate=1)
    assert result["nominal_delta_cny"] == pytest.approx(-.1)
    assert result["arms"]["e6_natural"]["title_stop_miss"]["count"] == 1
    revised = result["arms"]["e6_v2_natural"]
    assert "rows" not in revised and revised["rounds"] == dict(one=2, two=1, unknown=1, total=4)
    assert revised["bridge_fallbacks"] == revised["skip_miss"]["count"] == 1
    assert revised["body_stop_miss"]["rate"] == 1 and revised["title_stop_miss"]["rate"] is None
    totals = usage({"d-natural": result})
    assert totals["failures"] == 2 and totals["services"]["llm"]["requests"] == 8
    assert totals["nominal_cny"] == .7 and totals["paid_cny"] is None
    new["rows"].reverse()
    with pytest.raises(DataError, match="UNPAIRED_RUN"):
        summarize(report)


def test_historical_projection_and_sealed_development_pair_order():
    ids = [digest(i) for i in range(100)]
    profile = dict(version="p306-live-v1", embedding_revision="enc", rerank_revision="rank")
    scope = dict(split="Development", protocol="Distractor")
    trials = [dict(item=dict(sample_id=k), scope=scope, arm="e6_natural", index=digest([k]))
              for k in ids]
    history = dict(mode="online", comparison="adaptive_natural", ids=ids, profile=profile,
                   samples=[dict(trial=t, result="unused") for t in trials])
    assert _versions(history, "Distractor", SimpleNamespace(**profile), ids) == {
        t["item"]["sample_id"]: t["index"] for t in trials}
    with pytest.raises(DataError, match="CHANGED_BASELINE"):
        _versions(history, "Distractor", SimpleNamespace(**dict(profile, embedding_revision="other")), ids)
    with pytest.raises(DataError, match="WRONG_SCOPE"):
        _versions(history, "Pooled", SimpleNamespace(**profile), ids)

    samples = []
    for i, trial in enumerate(trials):
        for name in (["e6_natural", "e6_v2_natural"] if i % 2 == 0 else
                     ["e6_v2_natural", "e6_natural"]):
            samples.append(dict(trial=dict(trial, arm=name), result=None, error="TIMEOUT"))
    data = dict(history, samples=samples, run=_run_id("d-natural"), comparison="e6_v2_natural")
    assert len(_check_batch("d-natural", data, ids)) == 200
    samples.reverse()
    with pytest.raises(DataError, match="UNPAIRED_RUN"):
        _check_batch("d-natural", data, ids)
    samples.pop()
    with pytest.raises(DataError, match="INCOMPLETE_COHORT"):
        _check_batch("d-natural", data, ids)


def test_two_yuan_covers_all_four_batches_even_with_a_higher_deployment_limit():
    deployment = SimpleNamespace(paid_cny=10)
    assert sum(2 * _arm_nominal(25, deployment) for _ in BATCHES) == 2 * UNITS
    assert _arm_nominal(1, deployment) == UNITS // 100
    for amount in (0, 26, 100):
        with pytest.raises(DataError, match="INVALID_BUDGET"):
            _arm_nominal(amount, deployment)


@pytest.mark.skipif(sys.platform != "linux", reason="Uses the live runner's fcntl-backed budget types")
def test_four_independent_budgets_match_capacity_and_tighter_nominal_limit():
    from deeprag.multihop.experiment import live_profile

    profile = live_profile("enc", "rank")
    budgets = []
    for _, comparison in BATCHES.values():
        budget = batch_budget(comparison, profile, 3600, 25)
        budgets.append(budget)
        baseline = comparison.replace("_v2_", "_")
        assert budget.arms[comparison] == budget.arms[baseline]
        assert budget.arms[baseline].times(2) == budget.total
        assert budget.services["llm"].nominal == budget.total.nominal == UNITS // 2
        assert budget.arms["e5_natural"].requests == 0
    assert sum(b.total.nominal for b in budgets) == 2 * UNITS
    assert sum(b.services["llm"].tokens for b in budgets) == 18_889_600
    assert sum(b.services["embedding"].tokens for b in budgets) == 476_800
    assert sum(b.services["reranker"].tokens for b in budgets) == 61_440_000
    assert sum(b.total.pairs for b in budgets) == 120_000
    assert sum(b.total.requests for b in budgets) == 11_200


@pytest.mark.skipif(sys.platform != "linux", reason="Milvus Lite and pinned tokenizers on Linux")
def test_read_only_lite_projection_and_deployment_mismatch(tmp_path, real_root):
    from test_multihop import example

    from deeprag.multihop import scope_for
    from deeprag.multihop.experiment import live_profile
    from deeprag.retrieval.dense import DenseIndex
    from deeprag.retrieval.lite import Lite

    trial, res = example()
    chunks = res.index.chunks
    key = trial.item.sample_id
    scope = scope_for("Development", "Distractor", key, chunks)
    profile = live_profile("enc", "rank")
    index = DenseIndex(scope.identity, chunks, res.index.vectors, profile.space)
    # Only this test's synthetic vectors go into the temporary database.
    with Lite(tmp_path, build=True) as writer:
        writer.stage(index)
    assets = real_root / "acceptance"
    with Lite(tmp_path) as reader:
        args = ([(trial.item, chunks)], "Distractor", {key: index.version})
        paths = (reader, assets / "p201-1uBAJHD4/tokenizer.json", assets / "p204-tJRCwI9G/tokenizer.json")
        [(case, resources)] = _cases(*args, profile, *paths)
        case.validate(resources.index, profile)
        assert not reader.build and resources.meter == case.meter == "pinned"
        assert index.name in reader.ready
        with pytest.raises(DataError, match="UNPROVEN_SPACE"):
            _cases(*args, live_profile("changed", "rank"), *paths)
