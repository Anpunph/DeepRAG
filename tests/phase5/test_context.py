"""Synthetic whole-sentence and sealed-row fixtures, no external assets."""
import json
from dataclasses import asdict

import pytest

from deeprag.data.contracts import DataError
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


@pytest.mark.parametrize("batch", BATCHES)
def test_pairing_fixed_denominator_and_label_isolation(batch):
    data = fixture(batch)

    def run(facts):
        refs = [dict(sample_id=sid, gold=dict(supporting_facts=facts)) for sid in data["ids"]]
        return batch_rows(data, batch, refs)

    rows = run([["Atlas", 1], ["Jane", 1]])
    stats = summarize(rows)
    assert stats["paired"] == 1 and stats["n"] == 3
    assert stats["unavailable"] == {"historical_failure": 1, "missing_path": 1}
    assert stats["simulated"]["across"] == 1
    assert stats["simulated"]["fixed_rate"] == 1 / 3
    assert stats["missed"] == stats["recovered"] == 1
    assert stats["historical"]["omissions"] == {"BUDGET": 2}
    assert summarize(run([["Atlas", 0], ["Jane", 0]]))["degraded"] == 1
    assert rows[0]["mapping"] == run([["Other", 1]])[0]["mapping"]
    assert summarize(run([["Other", 1]]))["historical"]["retention"] is None
    data["samples"][0]["result"]["packed"]["mapping"] = {}
    with pytest.raises(DataError, match="HISTORICAL_PACK_DRIFT"):
        run([["Atlas", 1]])
