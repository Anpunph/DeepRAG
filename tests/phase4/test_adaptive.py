"""Real LangGraph, isolated workers and synthetic HTTP only. No benchmark inputs."""
import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from deeprag.data.contracts import DataError
from deeprag.evaluation.multihop import evaluate
from deeprag.generation.offline import QuestionInput
from deeprag.multihop import Budget, Bundle, ledger, profile, scope_for
from deeprag.multihop.experiment import experiment, live_profile, preflight
from deeprag.retrieval.dense import DenseIndex
from test_multihop import BOOKS, PEAKS, Fake, example, gold
from test_planning import SIMPLE, candidate, case, envelope, found


@pytest.fixture(autouse=True)
def registry(monkeypatch, tmp_path):
    monkeypatch.setattr(ledger, "REGISTRY", tmp_path / "registry")


def inputs(kind="bridge", protocol="Pooled", *, question=None, texts=None, name="one"):
    trial, resources = example(kind, name=name, texts=texts)
    split = "Mixed" if protocol == "Mixed" else "Development"
    scope = scope_for(split, protocol, trial.item.sample_id, resources.index.chunks)
    p = replace(profile(), version="p306-mock-v1")
    index = DenseIndex(scope.identity, resources.index.chunks, resources.index.vectors, p.space)
    item = replace(trial.item, question=question) if question else trial.item
    return replace(trial, item=item, scope=scope, index=index.version), replace(resources, index=index)


def execute(pair, fake, *, budget=None, name="run", comparison="e6"):
    data = asyncio.run(experiment(name, [pair], [pair[0].item.sample_id], comparison,
                                  budget or Budget.synthetic(1), mock=fake.transport))
    row, = data.data["samples"]
    assert row["error"] is None
    result = row["result"]
    queries = [t["query"] for t in result["traces"]]
    assert result["completed"] == len(queries) <= result["planned"] <= 2
    assert queries == [d["input"][0] for p, d in fake.requests if p == "embeddings"]
    assert "DO_NOT_KEEP" not in str(data.data)
    return result


def test_direct_only_for_self_contained_mixed_input():
    fake = Fake()
    result = execute(inputs(protocol="Mixed", question="Uppercase: Deep Rag", texts=[]), fake)
    assert result["route"] == "direct" and result["completed"] == 0
    assert result["prediction"]["answer"] == "DEEP RAG" and not result["prediction"]["citations"]
    assert not fake.requests and result["packed"] is None
    ordinary = execute(inputs("simple", "Mixed"), Fake("simple"), name="ordinary")
    assert ordinary["route"] == "single" and ordinary["completed"] == 1


@pytest.mark.parametrize("protocol", ["Distractor", "Pooled"])
def test_hotpot_cannot_opt_out_even_with_same_text(protocol):
    pair = inputs("simple", protocol, question="Uppercase: Deep Rag", texts=[])
    result = execute(pair, Fake("simple"))
    assert result["completed"] == 1 and result["traces"][0]["query"] == pair[0].item.question
    assert result["stop"] == "NO_PROGRESS" and result["prediction"]["error"] == "EMPTY_CONTEXT"


def test_simple_uses_original_once_and_does_not_emit_labels():
    fake = Fake("simple")
    result = execute(inputs("simple"), fake)
    assert (result["route"], result["route_reason"], result["stop"]) == (
        "single", "SINGLE_TARGET", "PLAN_COMPLETE")
    assert [t["query"] for t in result["traces"]] == [SIMPLE]
    assert set(result["trial"]["item"]) == {"sample_id", "question"}
    users = [json.loads(d["messages"][1]["content"]) for p, d in fake.requests if p == "completions"]
    assert users[0] == {"question": SIMPLE}
    assert users[1] == {"question": SIMPLE, "evidence": result["packed"]["request"]["context"]}
    assert result["trial"]["item"]["sample_id"] not in str(fake.requests)


def test_bridge_uses_bound_entity_and_no_third_hop():
    fake = Fake()
    result = execute(inputs(), fake)
    assert result["route"] == "multi" and result["route_reason"] == "DEPENDENT_SLOT"
    assert result["progress"][0] == dict(hop=1, pending=[2], seen=["Iris Vale"], reason="GROUNDED_BRIDGE")
    assert result["binding"]["sources"][0]["title"] == "Glass Harbor"
    assert [t["query"] for t in result["traces"]] == [
        "The author of Glass Harbor", "Which city is Iris Vale's birthplace?"]
    assert result["stop"] == "ROUND_LIMIT" and result["executed_depth"] == 2
    assert result["packed"]["stats"]["used"] <= 1200 and len(fake.requests) == 7


def test_bridge_target_document_already_visible():
    result = execute(inputs(texts=BOOKS + (("Iris Vale", "She lived in Lume."),)), Fake())
    assert result["progress"][0]["reason"] == "TARGET_TITLE_VISIBLE"
    assert result["completed"] == 1 and result["stop"] == "PLAN_COMPLETE"
    assert result["executed_depth"] == 1


@pytest.mark.parametrize("proposal,reason", [
    (dict(status="missing", candidates=[]), "MISSING"),
    (found(candidate(), status="ambiguous"), "AMBIGUOUS"),
    (found(candidate(refs=("S99",))), "UNKNOWN_REF"),
    (found(candidate(entity="Absent")), "UNSUPPORTED_ENTITY"),
])
def test_no_grounding_no_original_retry(proposal, reason):
    fake = Fake(fail=lambda path, data, n: envelope(proposal) if n == 4 else None)
    result = execute(inputs(), fake)
    assert result["progress"][0]["reason"] == reason
    assert result["completed"] == 1 and result["stop"] == "NO_PROGRESS"
    assert len(fake.requests) == 5 and not result["binding"]["entity"]


def test_normalized_duplicate_after_grounded_fill_never_dispatched():
    plan = case()
    plan["first"]["rewrite"] = "Iris Vale author of Glass Harbor"
    plan["second"]["rewrite"] = "{bridge}   AUTHOR OF Glass Harbor"
    fake = Fake(plan=plan)
    result = execute(inputs(), fake)
    assert result["binding"]["status"] == "found"
    assert result["stop"] == "DUPLICATE_QUERY" and result["completed"] == 1
    assert result["decisions"][-1]["query"] is None


def test_comparison_both_titles_in_first_projection():
    result = execute(inputs("comparison"), Fake("comparison"))
    assert result["route"] == "multi" and result["completed"] == 1
    assert result["progress"] == [dict(hop=1, seen=["Mount Ember", "Mount Jade"],
                                       pending=[], reason="BOTH_SUBJECTS_VISIBLE")]
    assert result["stop"] == "PLAN_COMPLETE" and result["binding"] is None


def test_comparison_mentions_only_do_not_count_as_reaching_either_document():
    texts = [("Atlas", "Mount Ember and Mount Jade are listed here.")]
    result = execute(inputs("comparison", texts=texts), Fake("comparison"))
    assert result["progress"] == [dict(hop=1, seen=[], pending=[1, 2], reason="FIRST_SUBJECT_MISSING")]
    assert result["completed"] == 1 and result["stop"] == "NO_PROGRESS"


def test_comparison_second_independent_of_first_text_and_hidden_pool():
    # The second document exists in the pool. It is below the visible cutoff on hop 1.
    texts = (("Mount Ember", "Height in meters in 1990 was 900."), PEAKS[0]) + tuple(
        (f"Notes {i}", "Ember height in meters in 1990.") for i in range(11))
    plan = case("comparison")
    for field, name in zip(("first", "second"), plan["subjects"]):
        plan[field]["rewrite"] = name + " height in meters 1990"
    fake = Fake("comparison", plan=plan)
    result = execute(inputs("comparison", texts=texts), fake)
    assert result["progress"][0]["pending"] == [2]
    assert result["progress"][0]["seen"] == ["Mount Ember"]
    assert result["completed"] == 2 and result["executed_depth"] == 1
    assert [t["query"] for t in result["traces"]] == [
        "Mount Ember height in meters 1990", "Mount Jade height in meters 1990"]
    assert {row["title"] for row in result["packed"]["mapping"].values()} >= {
        "Mount Ember", "Mount Jade"}
    assert result["window"] is result["binding"] is None
    assert result["stop"] == "ROUND_LIMIT" and len(fake.requests) == 6


def test_bad_plan_settled_falls_back_once():
    result = execute(inputs(), Fake(plan={**case(), "type": "private-label"}))
    assert result["plan"]["error"] and result["route"] == "single"
    assert result["stop"] == "PLAN_FAILED" and result["completed"] == 1
    assert result["traces"][0]["query"] == result["trial"]["item"]["question"]


def test_scope_and_live_admission_before_any_request():
    trial, res = inputs()
    fake = Fake()

    class Labeled(QuestionInput):
        supporting_facts = ["forbidden"]

    with pytest.raises(DataError, match="INVALID_TRIAL"):
        execute((replace(trial, item=Labeled(trial.item.sample_id, trial.item.question)), res), fake)
    with pytest.raises(DataError, match="WRONG_SCOPE"):
        execute((replace(trial, scope=replace(trial.scope, protocol="Mixed")), res), fake)
    with pytest.raises(DataError, match="MOCK_REQUIRED"):
        preflight("mixed", [inputs(protocol="Mixed")], [trial.item.sample_id],
                  "adaptive_natural", Budget.synthetic(3), live_profile("mock-a", "mock-b"))
    assert not fake.requests


def test_shared_budget_blocks_second_query_before_send():
    budget = Budget.synthetic(1)
    budget.arms["e6_natural"] = replace(budget.total, requests=4)
    fake = Fake()
    with pytest.raises(DataError, match="BUDGET_REQUESTS"):
        execute(inputs(), fake, budget=budget)
    assert [p for p, _ in fake.requests] == ["completions", "embeddings", "rerank", "completions"]


def test_expired_trial_never_starts_planning(monkeypatch):
    monkeypatch.setattr(ledger.Journal, "remaining", lambda self: 0)
    fake = Fake()
    with pytest.raises(DataError, match="DEADLINE"):
        execute(inputs(), fake)
    assert not fake.requests


def test_bridge_unknown_usage_freezes_without_answer_or_replan():
    fake = Fake(fail=lambda path, data, n: httpx.Response(500, json={}) if n == 4 else None)
    for reason in ("UNKNOWN_USAGE", "FROZEN"):
        with pytest.raises(DataError, match=reason):
            execute(inputs(), fake)
    assert len(fake.requests) == 4


@pytest.mark.parametrize("mode,depth", [("natural", 50), ("equal", 25)])
def test_three_arms_independent_and_resumable(mode, depth, real_root):
    pair = inputs("comparison")
    fake = Fake("comparison")
    args = ("paired", [pair], [pair[0].item.sample_id], "adaptive_" + mode, Budget.synthetic(3))
    bundle = asyncio.run(experiment(*args, mock=fake.transport))
    rows = bundle.data["samples"]
    assert [r["trial"]["arm"] for r in rows] == ["e4_" + mode, "e5_" + mode, "e6_" + mode]
    assert [r["result"]["completed"] for r in rows] == [1, 2, 1]
    assert [r["result"]["traces"][0]["depth"] for r in rows] == [50, depth, depth]
    tasks = [d["response_format"]["json_schema"]["name"] for path, d in fake.requests
             if path == "completions"]
    assert tasks.count("plan_v2") == 2 and tasks.count("answer_citations") == 3
    fake.requests.clear()
    assert asyncio.run(experiment(*args, mock=fake.transport)) == bundle and not fake.requests
    scorer = real_root / "upstream/hotpot"
    report = evaluate(bundle, [gold("comparison")], scorer)
    assert report["e6_minus_e4"]["paired"]["n"] == report["e6_minus_e5"]["paired"]["n"] == 1
    assert report["arms"]["e6_" + mode]["rows"][0]["route"] == "multi"
    with pytest.raises(DataError, match="INCOMPLETE_COHORT"):
        evaluate(Bundle.seal(dict(bundle.data, samples=rows[:-1])), [gold("comparison")], scorer)


def test_v2_single_lookup_skips_only_planning():
    question = "Where was Iris Vale born?"

    def answer(path, data, n):
        if path == "completions":
            assert data["response_format"]["json_schema"]["name"] == "answer_citations"
            user = json.loads(data["messages"][1]["content"])
            assert user["question"] == question and set(user) == {"question", "evidence"}
            return envelope(dict(answer="Lume", citations=["S1"]))

    fake = Fake(fail=answer)
    result = execute(inputs(question=question), fake, comparison="e6_v2")
    assert [path for path, _ in fake.requests] == ["embeddings", "rerank", "completions"]
    assert result["route"] == "single" and result["route_reason"] == "SINGLE_LOOKUP"
    assert result["plan"] is result["binding"] is None and result["executed_depth"] == 1
    assert result["traces"][0]["query"] == question and result["stop"] == "PLAN_COMPLETE"


@pytest.mark.parametrize("question", [
    "Where was the writer of Glass Harbor born?", "Who was older, Iris Vale or Mira Hale?",
    "What is Iris Vale's publisher's name?", "What is the city that Iris Vale lived in?",
])
def test_v2_uncertain_questions_keep_planning(question):
    from deeprag.multihop.adaptive import _single_lookup

    assert not _single_lookup(question)


@pytest.mark.parametrize("text,rounds", [
    ("Iris Vale lived in Lume.", 2),
    ("Mira Hale's birthplace was the city of Lume.", 2),
    ("Iris Vale's city of birthplace is unknown.", 2),
    ("Iris Vale's birthplace is the city of Lume.", 1),
])
def test_v2_bridge_requires_visible_target_and_attribute(text, rounds):
    result = execute(inputs(texts=BOOKS + (("Iris Vale", text),)), Fake(), comparison="e6_v2")
    assert result["binding"]["entity"] == "Iris Vale"
    assert result["completed"] == rounds
    if rounds == 1:
        assert result["progress"][0]["reason"] == "TARGET_ATTRIBUTE_VISIBLE"
    else:
        assert result["traces"][1]["query"] == "Which city is Iris Vale's birthplace?"
        assert result["stop"] == "ROUND_LIMIT"


@pytest.mark.parametrize("year,rounds", [(1990, 1), (1980, 2)])
def test_v2_comparison_needs_both_attributes_in_the_requested_year(year, rounds):
    plan = case("comparison")
    for field, name in zip(("first", "second"), plan["subjects"]):
        plan[field]["rewrite"] = name + " height in meters 1990"
    texts = (("Mount Ember", "Mount Ember had a height of 900 meters in 1990."),
             ("Mount Jade", f"Mount Jade had a height of 700 meters in {year}."))
    result = execute(inputs("comparison", texts=texts), Fake("comparison", plan=plan),
                     comparison="e6_v2")
    assert result["completed"] == rounds
    assert result["progress"][0]["pending"] == ([] if rounds == 1 else [2])
    assert result["stop"] == ("PLAN_COMPLETE" if rounds == 1 else "ROUND_LIMIT")


def missing_bridge(path, data, n):
    if path == "completions" and data["response_format"]["json_schema"]["name"] == "bridge_v1":
        return envelope(dict(status="missing", candidates=[]))


@pytest.mark.parametrize("mode,depth", [("natural", 50), ("equal", 25)])
def test_v2_pair_fallback_fusion_resume_and_score(mode, depth, real_root):
    pair = inputs()
    fake = Fake(fail=missing_bridge)
    arm = "e6_v2_" + mode
    args = ("contrast", [pair], [pair[0].item.sample_id], arm, Budget.synthetic(2))
    bundle = asyncio.run(experiment(*args, mock=fake.transport))
    baseline, variant = [r["result"] for r in bundle.data["samples"]]
    assert baseline["trial"]["arm"] == "e6_" + mode and variant["trial"]["arm"] == arm
    assert baseline["stop"] == "NO_PROGRESS" and baseline["completed"] == 1
    assert variant["progress"][0]["reason"] == "BRIDGE_FALLBACK"
    assert variant["completed"] == 2 and variant["executed_depth"] == 1
    assert [h["depth"] for h in variant["traces"]] == [depth, depth]
    assert not variant["decisions"][1]["dependency_complete"]
    original = variant["traces"][1]
    assert original["query"] == pair[0].item.question and original["decision"]["source"] == "original"
    assert variant["ranking"]["order"] == [key for key, _ in original["reranked"]]
    assert args[-1].arms[arm] == args[-1].arms["e6_" + mode]
    report = evaluate(bundle, [gold("bridge")], real_root / "upstream/hotpot")
    assert report["paired"]["n"] == 1 and report["arms"][arm]["rows"][0]["fallback"]
    from deeprag.evaluation.e6_pair import summarize

    assert summarize(report)["arms"][arm]["bridge_fallbacks"] == 1
    fake.requests.clear()
    assert asyncio.run(experiment(*args, mock=fake.transport)) == bundle and not fake.requests


def test_v2_fallback_cannot_repeat_original_or_bypass_budget():
    pair = inputs()
    plan = case()
    plan["first"]["rewrite"] = pair[0].item.question.upper()
    result = execute(pair, Fake(plan=plan, fail=missing_bridge), comparison="e6_v2")
    assert result["stop"] == "DUPLICATE_QUERY" and result["completed"] == 1

    budget = Budget.synthetic(1)
    budget.arms["e6_v2_natural"] = replace(budget.total, requests=4)
    fake = Fake(fail=missing_bridge)
    with pytest.raises(DataError, match="BUDGET_REQUESTS"):
        execute(pair, fake, budget=budget, name="cap", comparison="e6_v2")
    assert len(fake.requests) == 4


def test_v2_rejected_entity_never_enters_fallback_query():
    def forged_ref(path, body, n):
        if n == 4:
            return envelope(found(candidate("Unseen Name", refs=("S99",))))

    pair = inputs()
    result = execute(pair, Fake(fail=forged_ref), comparison="e6_v2")
    assert result["binding"]["reason"] == "UNKNOWN_REF"
    assert result["traces"][1]["query"] == pair[0].item.question
    assert "Unseen Name" not in str(result["decisions"])


def test_v2_unsettled_bridge_blocks_fallback():
    fake = Fake(fail=lambda path, body, n: httpx.Response(500, json={}) if n == 4 else None)
    with pytest.raises(DataError, match="UNKNOWN_USAGE"):
        execute(inputs(), fake, comparison="e6_v2")
    assert len(fake.requests) == 4


def test_v2_mock_only_and_independent_arm_budget():
    pair = inputs()
    args = ("admission", [pair], [pair[0].item.sample_id])
    budget = Budget.synthetic(2)
    with pytest.raises(DataError, match="MOCK_REQUIRED"):
        preflight(*args, "e6_v2", budget, live_profile("mock-a", "mock-b"))
    del budget.arms["e6_v2_equal"]
    with pytest.raises(DataError, match="INVALID_BUDGET"):
        preflight(*args, "e6_v2_equal", budget)


def test_v2_mixed_pair_scores_after_inference():
    from deeprag.data import mixed
    from deeprag.evaluation import routing

    visible, references = mixed.build(dict(Portland=("Iris Vale lived in Portland.",)), [
        ("Where did Iris Vale live?", mixed.Label("fact", ("single", 1), (("Portland", 0),))),
        ("Uppercase: docks", mixed.Label("transform", ("direct", 0))),
    ])
    pairs = []
    p = replace(profile(), version="p306-mock-v1")
    for item, chunks in visible:
        trial, res = example(chunks=chunks)
        scope = scope_for("Mixed", "Mixed", item.sample_id, chunks)
        index = DenseIndex(scope.identity, chunks, res.index.vectors, p.space)
        pairs.append((replace(trial, item=item, scope=scope, index=index.version),
                      replace(res, index=index)))

    def answer(path, body, n):
        if path == "completions" and body["response_format"]["json_schema"]["name"] == "answer_citations":
            return envelope(dict(answer="Portland", citations=["S1"]))

    fake = Fake("simple", fail=answer)
    bundle = asyncio.run(experiment("mixed", pairs, [t.item.sample_id for t, _ in pairs],
                                    "e6_v2_natural", Budget.synthetic(4), mock=fake.transport))
    bundle.verify()
    report = routing.evaluate(bundle.data, references)
    assert report["arms"]["e6_v2_natural"]["acceptable_path"]["count"] == 2
    assert report["arms"]["e6_natural"]["rounds"]["total"] == 1
    assert sum(body["response_format"]["json_schema"]["name"] == "plan_v2"
               for path, body in fake.requests if path == "completions") == 1
