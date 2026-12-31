"""Synthetic Mixed contract only. No runner, service, index or external assets."""
from collections import Counter
from dataclasses import asdict, replace

import pytest

from deeprag.data.contracts import DataError, digest
from deeprag.data.mixed import Label, build, synthetic
from deeprag.evaluation.routing import evaluate
from deeprag.generation.offline import QuestionInput
from deeprag.retrieval.chunks import Chunk


def sample(item, ref, route, rounds, arm="e6_natural"):
    scope = dict(protocol="Mixed", split="Mixed", owner=item.sample_id, catalog=ref.catalog)
    trial = dict(arm=arm, item=asdict(item), scope=scope, index="same-index")
    if route == "failure":
        return dict(trial=trial, result=None, error="TIMEOUT")
    prediction = dict(sample_id=item.sample_id, answer=item.question.removeprefix("Uppercase: ").upper())
    result = dict(trial=trial, planned={"direct": 0, "single": 1, "multi": 2}[route],
                  completed=rounds, traces=[{} for _ in range(rounds)], prediction=prediction,
                  packed=None if not rounds else {"mapping": {}})
    if arm in ("e6_natural", "e6_v2_natural"):
        result["route"] = route
    return dict(trial=trial, result=result, error=None)


def experiment(inputs, ref, paths):
    rows = [sample(item, ref, *paths[item.question]) for item, _ in inputs]
    return dict(comparison="e6", mode="mock", ids=[q.sample_id for q, _ in inputs], samples=rows)


def test_projection_uses_fixed_shared_corpus_and_opaque_ids():
    inputs, ref = synthetic()
    assert Counter(x.task for x in ref.labels.values()) == dict.fromkeys(
        ("transform", "fact", "comparison", "bridge"), 2)
    assert len(inputs) == len(ref.labels) == 8
    assert inputs == synthetic()[0]
    for item, chunks in inputs:
        assert type(item) is QuestionInput and set(asdict(item)) == {"sample_id", "question"}
        assert len(item.sample_id) == 64 and item.sample_id in ref.labels
        assert chunks is inputs[0][1] and all(type(c) is Chunk for c in chunks)
        assert ref.catalog == digest([c.visible() for c in chunks])
    docs = {"A": ("One.", "Two."), "B": ("Three.",)}
    a = Label("comparison", ("single", 1), (("A", 0), ("B", 0)), (("multi", 2),))
    b = Label("bridge", ("multi", 2), (("B", 0), ("A", 1)))
    first, _ = build(docs, [("Question?", a), ("Another?", b)])
    second, _ = build(docs, [("Another?", a), ("Question?", b)])
    assert first == second


def test_first_route_equivalents_and_actual_rounds_are_distinct():
    inputs, ref = synthetic()
    paths = {q.question: ref.labels[q.sample_id].shortest for q, _ in inputs}
    comparisons = [q for q, _ in inputs if ref.labels[q.sample_id].task == "comparison"]
    for n, q in enumerate(comparisons, 1):
        paths[q.question] = ("multi", n)
    data = experiment(inputs, ref, paths)
    data["samples"].reverse()
    arm = evaluate(data, ref)["arms"]["e6_natural"]
    assert arm["confusion"]["single"] == dict(direct=0, single=2, multi=2, failure=0)
    assert arm["acceptable_path"] == dict(count=8, n=8, rate=1)
    assert arm["excess_retrieval"]["count"] == 0
    assert arm["rounds"] == dict(n=8, total=9, mean=9 / 8, histogram={"0": 2, "1": 3, "2": 3})
    assert arm["by_task"]["transform"]["missed_retrieval"] == dict(count=0, n=0, rate=None)
    assert arm["transform_exact"] == dict(count=2, n=2, rate=1)
    assert arm["evidence_complete"] == dict(count=0, n=6, rate=0)


def test_missed_excess_wrong_first_route_failure_and_pending():
    fact = Label("fact", ("single", 1), (("A", 0),))
    bridge = Label("bridge", ("multi", 2), (("A", 0), ("B", 0)))
    inputs, ref = build({"A": ("One.",), "B": ("Two.",)}, [
        ("Uppercase: a", Label("transform", ("direct", 0))), ("Skip?", fact),
        ("Early?", bridge), ("Extra?", fact), ("Wrong?", fact), ("Failed?", bridge),
        ("Pending?", Label("bridge", None)), ("Good?", fact)])
    data = experiment(inputs, ref, {
        "Uppercase: a": ("single", 1), "Skip?": ("direct", 0), "Early?": ("multi", 1),
        "Extra?": ("multi", 2), "Wrong?": ("multi", 1), "Failed?": ("failure", None),
        "Pending?": ("single", 1), "Good?": ("single", 1)})
    for row in data["samples"]:
        question = row["trial"]["item"]["question"]
        if question == "Good?":
            row["result"]["packed"]["mapping"] = {"S1": dict(title="A", sent_id=0)}
        if question == "Uppercase: a":
            row["result"]["prediction"]["answer"] = "a"
    arm = evaluate(data, ref)["arms"]["e6_natural"]
    assert arm["n"] == 8 and arm["judged"] == 7 and arm["unresolved"] == 1
    assert arm["acceptable_path"] == dict(count=1, n=7, rate=1 / 7)
    assert arm["missed_retrieval"] == dict(count=2, n=6, rate=2 / 6)
    assert arm["excess_retrieval"] == dict(count=2, n=7, rate=2 / 7)
    assert arm["wrong_route"] == dict(count=1, n=7, rate=1 / 7)
    assert arm["confusion"]["multi"]["failure"] == arm["technical_failures"] == 1
    assert arm["rounds"]["n"] == 7 and arm["rounds"]["histogram"]["0"] == 1
    assert arm["transform_exact"]["rate"] == 0
    assert arm["evidence_complete"] == dict(count=1, n=6, rate=1 / 6)
    assert arm["by_task"]["comparison"]["acceptable_path"]["rate"] is None


def test_fixed_arms_paired_by_id_not_order_or_completed_count():
    inputs, ref = synthetic()
    rows = [sample(q, ref, route, 1, arm) for q, _ in inputs
            for arm, route in [("e5_natural", "multi"), ("e4_natural", "single"),
                               ("e6_natural", "single")]]
    data = dict(comparison="adaptive_natural", ids=list(ref.labels), mode="mock", samples=rows)
    arms = evaluate(data, ref)["arms"]
    assert arms["e5_natural"]["confusion"]["single"]["multi"] == 4
    assert arms["e4_natural"]["confusion"]["single"]["single"] == 4
    with pytest.raises(DataError, match="UNPAIRED_RUN"):
        evaluate(dict(data, samples=rows + rows[:1]), ref)
    with pytest.raises(DataError, match="INCOMPLETE_COHORT"):
        evaluate(dict(data, samples=rows[:-1]), ref)
    rows[-1]["trial"]["index"] = "different"
    with pytest.raises(DataError, match="UNPAIRED_RUN"):
        evaluate(data, ref)


def test_no_observed_rounds_and_unresolved_truth_are_not_zero_hop_hits():
    inputs, ref = build({"A": ("One.",)}, [("Q", Label("fact", None))])
    data = experiment(inputs, ref, {"Q": ("failure", None)})
    arm = evaluate(data, ref)["arms"]["e6_natural"]
    assert arm["unresolved"] == arm["technical_failures"] == 1
    assert arm["acceptable_path"] == dict(count=0, n=0, rate=None)
    assert arm["rounds"]["n"] == 0 and arm["rounds"]["mean"] is None
    assert not any(sum(row.values()) for row in arm["confusion"].values())


def test_v2_pair_uses_judged_ids_and_keeps_failures():
    fact = Label("fact", ("single", 1), (("A", 0),))
    inputs, refs = build({"A": ("One.",)}, [
        ("Gain?", fact), ("Loss?", fact), ("Stable?", fact), ("Pending?", Label("fact", None))])
    samples = []
    for q, _ in inputs:
        base = ("failure", None) if q.question == "Gain?" else ("single", 1)
        revised = ("failure", None) if q.question == "Loss?" else ("single", 1)
        samples.append(sample(q, refs, *base))
        row = sample(q, refs, *revised, arm="e6_v2_natural")
        if row["result"]:
            row["result"]["route_reason"] = "SINGLE_LOOKUP"
        samples.append(row)
    data = dict(ids=[q.sample_id for q, _ in inputs], samples=samples[::-1],
                comparison="e6_v2_natural", mode="mock")
    report = evaluate(data, refs)
    assert report["paired"]["n"] == 3
    assert report["paired"]["metrics"]["acceptable_path"]["delta"] == 0
    assert report["arms"]["e6_v2_natural"]["planning_skipped"] == 3
    assert report["arms"]["e6_v2_natural"]["technical_failures"] == 1
    assert report["arms"]["e6_natural"]["unresolved"] == 1
    data["samples"].pop()
    with pytest.raises(DataError, match="INCOMPLETE_COHORT"):
        evaluate(data, refs)


def test_reject_invalid_gold_and_cross_scope_or_inconsistent_results():
    label = Label("fact", ("single", 1), (("A", 0),))
    with pytest.raises(DataError, match="UNALIGNED_GOLD"):
        build({"A": ("One.",)}, [("Q", replace(label, facts=(("A", 1),)))])
    with pytest.raises(DataError, match="INVALID_PATH"):
        build({"A": ("One.",)}, [("Q", replace(label, equivalents=(("direct", 0),)))])
    inputs, ref = build({"A": ("One.",)}, [("Q", label)])
    data = experiment(inputs, ref, {"Q": ("single", 1)})
    row, = data["samples"]
    row["result"]["completed"] = 0
    with pytest.raises(DataError, match="INVALID_ROUTE"):
        evaluate(data, ref)
    row["result"]["completed"] = 1
    row["result"]["traces"] = []
    with pytest.raises(DataError, match="INVALID_ROUTE"):
        evaluate(data, ref)
    row["result"]["traces"] = [{}]
    row["trial"]["item"]["task"] = "fact"
    with pytest.raises(DataError, match="WRONG_SCOPE"):
        evaluate(data, ref)
    del row["trial"]["item"]["task"]
    row["trial"]["scope"]["protocol"] = "Pooled"
    with pytest.raises(DataError, match="WRONG_SCOPE"):
        evaluate(data, ref)
