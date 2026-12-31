"""Synthetic whole-sentence and sealed-row fixtures, no external assets."""
import json
from dataclasses import asdict, replace

import pytest

from deeprag.data.contracts import DataError
from deeprag.data.models import Document
from deeprag.evaluation.evidence import bind_sources
from deeprag.evaluation.multihop import evidence
from deeprag.experiments.context_replay import BATCHES, batch_rows, summarize
from deeprag.generation import context, offline
from deeprag.retrieval.chunks import windows

ITEM = offline.QuestionInput("one", "Where was the director of Atlas born?")
A, = windows("Atlas", ("Plot " * 107, "Atlas was directed by Jane.", "Other facts."))
B, = windows("Jane", ("Career " * 87, "Jane was born in Rome.", "Jane was born in Rome."))
QUERIES = ["Who directed Atlas?", "Where was Jane born?"]
ORIGINS = {c.chunk_id: [dict(hop=h, rank=1)] for h, c in enumerate((A, B), 1)}
BINDING = dict(status="found", entity="Jane", sources=[dict(document_id=A.document_id, sent_id=1)])


def test_bridge_attribute_and_identity_under_pressure():
    result = context.govern(ITEM, [A, B, A], QUERIES, ORIGINS, binding=BINDING, budget=80)
    assert result.request.context == "[Atlas]\n[S1] Atlas was directed by Jane.\n[Jane]\n[S2] Jane was born in Rome.\n"
    assert result.request.allowed == ("S1", "S2")
    assert [(r["chunk_id"], r["sent_id"]) for r in result.mapping.values()] == [
        (A.chunk_id, 1), (B.chunk_id, 1)]
    assert [d["hop"] for d in result.stats["allocation"]] == [1, 2]
    assert [d["ref"] for d in result.stats["allocation"]] == ["S1", "S2"]
    assert len(result.stats["skipped"]) == 4
    assert sum(d["cost"] for d in result.stats["allocation"]) == result.stats["used"]
    assert {r["reason"] for r in result.stats["skipped"]} == {"BUDGET", "DUPLICATE"}


def test_token_ceiling_skips_whole_line_and_keeps_complement():
    c, = windows("Atlas", ("界" * 900, " ", "Atlas 1999."))
    result = context.govern(ITEM, [c], QUERIES[:1], {c.chunk_id: [dict(hop=1, rank=1)]})
    assert result.request.context == "[Atlas]\n[S1] Atlas 1999.\n"
    assert {r["reason"] for r in result.stats["skipped"]} == {"TOKEN_BOUND", "EMPTY"}


def test_identical_attributes_support_distinct_comparison_subjects():
    item = offline.QuestionInput("compare", "Were Alpha and Beta born in the same city?")
    left, = windows("Alpha", ("Born in Rome.", "A long career."))
    right, = windows("Beta", ("Born in Rome.",))
    origins = {left.chunk_id: [dict(hop=1, rank=1)], right.chunk_id: [dict(hop=2, rank=1)]}
    packed = context.govern(item, [left, right], ["Alpha born", "Beta born"], origins,
                            subjects=("Alpha", "Beta"), budget=60)
    assert [(r["title"], r["sent_id"]) for r in packed.mapping.values()] == [
        ("Alpha", 0), ("Beta", 0)]


def test_spent_share_moves_second_hop_forward_then_releases_remainder():
    left, = windows("Atlas", ("Atlas directed by Jane in London.", "Director won awards."))
    right, = windows("Jane", ("Jane lived abroad.",))
    origins = {left.chunk_id: [dict(hop=1, rank=1)], right.chunk_id: [dict(hop=2, rank=1)]}
    def order(limit):
        packed = context.govern(ITEM, [left, right], QUERIES, origins, budget=limit)
        return [d["hop"] for d in packed.stats["allocation"]]

    assert order(1200) == [1, 1, 2]
    assert order(115) == [1, 2, 1]


def fixture(batch):
    protocol, arm = BATCHES[batch]
    trial = dict(item=asdict(ITEM), scope=dict(split="Development", protocol=protocol), arm=arm)
    traces = [dict(query=q, chunks={c.chunk_id: c.visible()}, reranked=[[c.chunk_id, 1]])
              for q, c in zip(QUERIES, (A, B), strict=True)]
    old = offline.pack(ITEM, [A, B], leaders=tuple(ORIGINS), fits=context.fits)
    result = dict(trial=trial, traces=traces, binding=BINDING, packed=asdict(old),
                  ranking=dict(order=list(ORIGINS), origins=ORIGINS))
    failed = dict(trial=dict(trial, item=dict(sample_id="two")), error="HTTP_429", result=None)
    data = dict(ids=["one", "two", "three"], comparison=arm, mode="online",
                samples=[dict(trial=trial, result=result, error=None), failed])
    return json.loads(json.dumps(data))


def references(ids, facts, chunks=(A, B)):
    docs = [Document(c.document_title, c.sentences).visible() for c in chunks]
    refs = [dict(sample_id=sid, document_ids=[d["document_id"] for d in docs],
                 gold=dict(supporting_facts=facts)) for sid in ids]
    return bind_sources(refs, docs)


def test_pooled_same_sentence_in_another_document_version_is_not_evidence():
    # Even the cited sentence is identical. Only the rest of the document differs.
    other, = windows("Atlas", (A.sentences[0], "Another edition.", "Other facts."))
    data = fixture("p-natural")
    refs = references(data["ids"], [["Atlas", 0]], (other,))
    rows = batch_rows(data, "p-natural", refs)
    row = rows[0]
    assert row["version_collisions"] == [(A.document_id, 0)]
    assert row["top"] == 0 and row["per_hop"] == [0, 0]
    assert all(not row[name]["complete"] for name in ("historical", "v1", "simulated"))
    assert not any(row["without"].values()) and summarize(rows)["missed"] == 0

    result = data["samples"][0]["result"]
    for trace in result["traces"]:
        trace["pool"] = trace["reranked"]
    catalog = {c.chunk_id: c for c in (A, B, other)}
    assert evidence(result, catalog, refs[0])["latest_rank"] is None
    result["ranking"]["order"].append(other.chunk_id)
    result["traces"][1]["pool"].append([other.chunk_id, 0])
    ev = evidence(result, catalog, refs[0])
    assert ev["latest_rank"] == 3 and ev["packing_loss"] == 1
    assert ev["metrics"]["packed"] == 0
    result["packed"]["mapping"]["S1"]["document_id"] = other.document_id
    with pytest.raises(DataError, match="UNMAPPED_EVIDENCE"):
        evidence(result, catalog, refs[0])


def test_unresolved_source_and_changed_support_text_are_not_scored():
    with pytest.raises(DataError, match="SOURCE_MISMATCH"):
        bind_sources([dict(document_ids=["absent"], gold=dict(supporting_facts=[["Atlas", 0]]))], [])
    ref, = references(["one"], [["Atlas", 1]])
    changed = replace(A, sentences=("One.", "Wrong.", "Three."))
    with pytest.raises(DataError, match="SOURCE_MISMATCH"):
        evidence({}, {changed.chunk_id: changed}, ref)


def test_grouped_cost_matches_real_renderer_with_escaping_overlap_and_two_digit_ids():
    hits = list(windows('A "title"', tuple(f'第{i}句 \\ "é"\t' for i in range(12)), size=4, overlap=1))
    hits.extend(windows("B", ("tail",)))
    baseline = offline.pack(ITEM, hits, leaders=(hits[0].chunk_id, hits[-1].chunk_id))
    cost = context.grouped_cost(hits, baseline.request, context.input_tokens(baseline.request))
    for n in (1, 9, 10, 12, 13):
        expected = offline.pack(ITEM, hits, budget=1200)
        keys = [(r["document_id"], r["sent_id"]) for r in expected.mapping.values()][:n]
        selected = [replace(c, sentence_ids=tuple(i for i in c.sentence_ids if (c.document_id, i) in keys),
                            sentences=tuple(t for i, t in zip(c.sentence_ids, c.sentences, strict=True)
                                            if (c.document_id, i) in keys)) for c in hits]
        rendered = offline.pack(ITEM, selected, fits=context.fits)
        assert cost(set(keys)) == (rendered.stats["used"], context.input_tokens(rendered.request))


def test_regroup_spends_repeated_heading_on_a_whole_line():
    left, = windows("Long title", ("First.", "Second.", "Third."))
    right, = windows("R", ("Other.",))
    hits = [left, right]
    budget = offline.pack(ITEM, hits).stats["used"]
    old = offline.pack(ITEM, hits, leaders=(left.chunk_id, right.chunk_id), budget=budget)
    new = context.refine(ITEM, hits, old)
    assert len(old.mapping) == 3 and len(new.mapping) == 4
    assert new.stats["used"] == budget and not new.stats["skipped"]
    assert new.request.context.count("[Long title]") == 1
    assert new.mapping["S3"]["sent_id"] == 2 and new.mapping["S4"]["chunk_id"] == right.chunk_id


def test_only_one_tail_swap_for_missing_bridge_preserves_leaders(monkeypatch):
    left, = windows("L", ("First.", "Unrelated filler text.", "More filler text."))
    right, = windows("R", ("Second.",))
    extra, = windows("Atlas", ("Jane directed it.",))
    hits = [left, right, extra]
    leaders = (left.chunk_id, right.chunk_id)
    budget = offline.pack(ITEM, hits[:2], leaders=leaders).stats["used"]
    old = offline.pack(ITEM, hits, budget=budget, leaders=leaders)
    assert context.refine(ITEM, hits, old) is old
    binding = dict(status="found", entity="Jane", sources=[dict(document_id=extra.document_id, sent_id=0)])
    from unittest.mock import Mock

    render = Mock(wraps=offline.pack)
    bound = Mock(wraps=context.input_tokens)
    monkeypatch.setattr(offline, "pack", render)
    monkeypatch.setattr(context, "input_tokens", bound)
    audit = {}
    new = context.refine(ITEM, hits, old, binding=binding, diagnostics=audit)
    assert render.call_count == 1 and bound.call_count == 2
    assert audit["trials"][extra.document_id, 0]["attempts"] == [
        ((left.document_id, 2), "BUDGET"), ((left.document_id, 1), None)]
    assert [(r["title"], r["sent_id"]) for r in new.mapping.values()] == [
        ("L", 0), ("L", 2), ("R", 0), ("Atlas", 0)]
    assert [r["reason"] for r in new.stats["skipped"]] == ["LOCAL_SWAP"]
    assert new.stats["used"] <= budget and context.fits(new.request)


def test_target_exchange_cannot_bypass_input_bound():
    left, = windows("L", ("Lead.", "x" * 950))
    target, = windows("Beta", ("界" * 700,))
    old = offline.pack(ITEM, [left, target], fits=context.fits)
    audit = {}
    assert context.refine(ITEM, [left, target], old, subjects=("Beta",), diagnostics=audit) is old
    trial = audit["trials"][target.document_id, 0]
    assert trial["direct"] == "BUDGET" and trial["outcome"] == "no_fit"
    assert trial["attempts"] == [((left.document_id, 1), "TOKEN_BOUND")]


def single_gap(subjects, filler, sentence, bridge=None):
    data = fixture("p-equal")
    result = data["samples"][0]["result"]
    left, = windows("L", ("Lead.", filler))
    target, = windows("T", (sentence, bridge) if bridge else (sentence,))
    binding = None
    if bridge:
        binding = dict(status="found", entity="Jane", sources=[dict(document_id=target.document_id, sent_id=1)])
    hits = [left, target]
    ids = [c.chunk_id for c in hits]
    result.update(traces=[dict(query=ITEM.question, chunks={c.chunk_id: c.visible() for c in hits},
                               reranked=[[cid, 1] for cid in ids])],
                  ranking=dict(order=ids, origins={cid: [dict(hop=1, rank=i)] for i, cid in enumerate(ids, 1)}),
                  packed=asdict(offline.pack(ITEM, hits, fits=context.fits)),
                  plan=dict(subjects=subjects), binding=binding)
    refs = references(data["ids"], [["T", 0]], hits)
    return batch_rows(json.loads(json.dumps(data)), "p-equal", refs)


def test_hypothetical_swap_uses_target_eligibility_before_the_actual_bridge_swap():
    # Each candidate fits in place of the filler, but the two cannot fit together.
    rows = single_gap(["T"], "x" * 1150, "Target fact. " * 50, bridge="Jane directed T. " * 40)
    report = summarize(rows)
    counts = report["repairs"]
    assert report["swaps"] == counts["attempts"] == 1 and report["recovered"] == 0
    assert counts["missed_kinds"] == {"ordinary": 1}
    assert counts["missed_outcomes"] == {"ineligible": 1}
    assert counts["single_gap_rows"] == {"eligible": 1}


def test_historical_token_skip_is_not_a_character_limit_or_a_feasible_swap():
    rows = single_gap(["T"], "Short.", "界" * 700)
    report = summarize(rows)
    counts = report["repairs"]
    assert counts["historical_limits"] == counts["direct_limits"] == {"TOKEN_BOUND": 1}
    assert counts["swap_limits"] == report["simulated"]["omissions"] == {"TOKEN_BOUND": 1}
    assert counts["single_gap_rows"] == {"budget": 1} and counts["gold_fits"] == 0


@pytest.mark.parametrize("subjects,outcome,opportunity", [
    ([], "ineligible", "ineligible"),
    (["T", "L"], "no_tail", "protected_only"),
    (["T"], "swapped", "eligible"),
])
def test_single_gap_diagnostics_distinguish_policy_from_budget(subjects, outcome, opportunity):
    rows = single_gap(subjects, "x" * 1150, "The missing fact is in this document.")
    report = summarize(rows)
    counts = report["repairs"]
    assert counts["historical_limits"] == {"BUDGET": 1}
    assert counts["single_gap_rows"] == {opportunity: 1}
    assert counts["missed_outcomes"] == {outcome: 1} and counts["gold_fits"] == 1
    assert counts["attempts"] == report["swaps"] == report["recovered"] == int(outcome == "swapped")
    assert rows[0]["repairs"]["protection"][0]["reasons"][0] == "first"
    json.dumps(rows)


def test_bridge_repair_already_covers_target_without_evicting_a_tail():
    left, = windows("A long title for the first retrieved document",
                    ("Lead.", "A supporting detail from the first document."))
    right, = windows("R", ("Second.",))
    target, = windows("Atlas", ("Atlas is a feature film.", "Jane directed Atlas."))
    hits = [left, right, target]
    leaders = (left.chunk_id, right.chunk_id)
    budget = offline.pack(ITEM, hits[:2], leaders=leaders).stats["used"]
    old = offline.pack(ITEM, hits, budget=budget, leaders=leaders)
    binding = dict(status="found", entity="Jane", sources=[dict(document_id=target.document_id, sent_id=1)])
    new = context.refine(ITEM, hits, old, subjects=("Atlas",), binding=binding)
    assert [(r["chunk_id"], r["sent_id"]) for r in new.mapping.values()] == [
        (left.chunk_id, 0), (left.chunk_id, 1), (right.chunk_id, 0), (target.chunk_id, 1)]


@pytest.mark.parametrize("batch", BATCHES)
def test_pairing_fixed_denominator_and_label_isolation(batch):
    data = fixture(batch)

    def run(facts):
        other, = windows("Other", ("Unknown.", "Elsewhere."))
        refs = references(data["ids"], facts, (A, B, other))
        return batch_rows(data, batch, refs)

    rows = run([["Atlas", 1], ["Jane", 1]])
    stats = summarize(rows)
    assert stats["paired"] == 1 and stats["n"] == 3
    assert stats["unavailable"] == {"historical_failure": 1, "missing_path": 1}
    assert stats["v1"]["across"] == 1
    assert stats["v1"]["fixed_rate"] == 1 / 3
    assert stats["missed"] == stats["v1_recovered"] == 1
    assert stats["changed"] == stats["recovered"] == 0
    assert stats["historical"]["omissions"] == {"BUDGET": 2}
    leaders = summarize(run([["Atlas", 0], ["Jane", 0]]))
    assert leaders["v1_degraded"] == 1 and leaders["degraded"] == 0
    assert leaders["simulated"]["across"] == 1
    assert leaders["v1_diagnostics"]["historical"]["repeated_headers"] == 8
    assert rows[0]["mapping"] == run([["Other", 1]])[0]["mapping"]
    assert summarize(run([["Other", 1]]))["historical"]["retention"] is None
    data["samples"][0]["result"]["packed"]["mapping"] = {}
    with pytest.raises(DataError, match="HISTORICAL_PACK_DRIFT"):
        run([["Atlas", 1]])
