from dataclasses import asdict, replace

import pytest

from deeprag.data.contracts import DataError, digest, write_json
from deeprag.evaluation.paired import aggregate, complement, paired
from deeprag.experiments import dense_eval as ev
from deeprag.experiments.dense_eval import validate
from deeprag.retrieval.dense import compare
from deeprag.retrieval.chunks import windows


def test_five_exclusive_groups_and_denominators():
    gold = {1, 2}
    rows = []
    for a, b in ((gold, gold), (gold, {1}), ({1}, gold), ({1}, {2}), ({1}, {1})):
        rows.append(dict(complement(gold, a, b), depth={"bm25": 2, "dense": 2},
                         jaccard=len(a & b) / len(a | b), k=10))
    totals = aggregate(rows)
    assert totals["partition"] == [1, 1, 1, 1, 1]
    for method in ("dense", "bm25"):
        assert totals[method]["recovered"] == 2
        assert totals[method]["missing"] == 3
        assert totals[method]["rate"] == 2 / 3
        assert aggregate(rows[:1])[method]["rate"] is None
    with pytest.raises(DataError):
        complement(set(), set(), set())


def fixture():
    alias, catalog, docs, refs = {}, {}, {}, []
    for i in (0, 1):
        title, sentences = f"Title {i}", ["first", "second"]
        chunk = windows(title, tuple(sentences))[0]
        alias[chunk.document_id] = [{"sample_id": "key", "position": i, "origin": "fake",
                                     "projection_id": digest({"document_title": title,
                                                              "sentences": sentences})}]
        catalog[chunk.chunk_id] = chunk
        docs[title] = {"position": i, "sentences": sentences}
        refs.append([title, 1])
    labels = {"key": dict(sample_id="key", origin="fake", originals=docs, facts=refs,
                          corpus_version="scope", question="Which Title?")}
    scopes = {"scope": dict(participants=["key"], aliases=alias, catalog=catalog,
                            index_version="bm25")}
    b = dict(sample_id="key", corpus_version="scope", index_version="bm25", error=None,
             ranking=[[next(iter(catalog)), 0.7]])
    d = dict(b, index_version="dense", ranking=[[k, .5] for k in sorted(catalog)])
    return {"participants": ["key"]}, labels, scopes, [b], [d], {"scope": "dense"}


def test_paired_fixed_denominator_bootstrap_and_reject_invalid():
    args = fixture()
    stats, rows = paired(*args)
    assert stats["bootstrap"]["metrics"]["CER@10"]["ci95"] == [1, 1]
    assert stats["depths"]["50"]["partition"] == [0, 0, 1, 0, 0]
    assert stats["dense"]["packed"] == 1 and not rows[0]["bm25"]["packing"]["complete"]
    args[4][0].update(ranking=[], error="TECHNICAL_ERROR")
    stats, rows = paired(*args)
    assert stats["dense"]["n"] == stats["dense"]["errors"] == 1
    assert stats["dense"]["packed"] == 0
    args[4].clear()
    with pytest.raises(DataError):
        paired(*args)


def test_replay_detects_changed_trace():
    _, labels, scopes, e1, e2, _ = fixture()
    row = dict(e2[0], query=digest(labels["key"]["question"]), bm25=e1[0],
               trace={"raw": e2[0]["ranking"], "full": {}})
    with pytest.raises(DataError):
        validate(row, e1[0], scopes["scope"], labels["key"]["question"])


@pytest.fixture
def scoring(tmp_path, monkeypatch):
    """One sealed synthetic pair. Exercise publication and replay without a model or DB."""
    meta, labels, scopes, e1, e2, _ = fixture()
    spec = {"scope": "scope"}
    versions = {"scope": digest(spec)}
    receipt = {"build": {"versions": versions}}
    source = tmp_path / "source"
    write_json(source / "checksums.json", {})
    write_json(source / "evaluation/Smoke/Distractor/metrics.json", {"n": 1})
    plan = {"settings": ev.SETTINGS.snapshot(), "limits": asdict(ev.dense_plan()),
            "source": digest({})}
    raw = e2[0]["ranking"]
    direct = {str(k): dict(raw=raw, ns=100, **compare(raw, raw, k)) for k in (10, 50)}
    trace = dict(full=compare(raw, raw, len(raw)), raw=raw, direct=direct, full_ns=200)
    row = dict(e2[0], index_version=versions["scope"], query=digest(labels["key"]["question"]),
               bm25=dict(e1[0], ns=50), trace=trace, online_s=None)
    sealed = {"spec": spec, "rows": [row]}
    stamp = {"files": {}, "code_digest": digest({}), "commit": ev.BASE}
    manifest = {"plan": digest(plan), "receipt": digest(receipt), "code": stamp,
                "files": {"scope.json": digest(sealed)}}
    ranks = tmp_path / "rankings"
    write_json(ranks / "scope.json", sealed)
    write_json(ranks / "manifest.json", manifest)
    write_json(tmp_path / "active.json", {"ranking_digest": digest(manifest), "versions": versions})
    for name, value in dict(ROOT=tmp_path, SOURCE=source, E1=digest({}), RANKS=ranks,
                            SCORES=tmp_path / "evaluation", SIZES={"Smoke": 1},
                            PROTOCOLS=("Distractor",)).items():
        monkeypatch.setattr(ev, name, value)
    monkeypatch.setattr(ev, "_receipt", lambda: (plan, receipt))
    monkeypatch.setattr(ev, "load_run", lambda *_: (meta, labels, scopes, e1, []))
    monkeypatch.setattr(ev, "code_stamp", lambda: stamp)
    return plan


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("change", ["budget", "top_k", "strategy", "forged", "stale", "limits"])
def test_config_drift_rejected_before_scoring(scoring, monkeypatch, change, replay):
    current = ev.SETTINGS
    changed = replace(current, context=replace(current.context, budget=1))
    if change == "top_k":
        changed = replace(current, retrieval=replace(current.retrieval, top_k=5))
    elif change == "strategy":
        changed = replace(current, retrieval=replace(current.retrieval, strategy="dense"))
    elif change == "forged":
        scoring["settings"] = changed.snapshot()  # Self-consistent, but not the approved digest.
    elif change == "stale":
        scoring["settings"]["effective_config"]["context"]["budget"] = 1
        changed = current
    elif change == "limits":
        scoring["limits"]["depth"] = 10
        changed = current
    monkeypatch.setattr(ev, "SETTINGS", changed)
    monkeypatch.setattr(ev, "load_config", lambda: changed)
    monkeypatch.setattr(ev, "paired", lambda *_: pytest.fail("scored incompatible inputs"))
    with pytest.raises(DataError, match="SCORE_CONFIG_MISMATCH"):
        ev.score(replay)
    assert not ev.SCORES.exists()


def test_recheck_before_publication(scoring, monkeypatch):
    current = ev.SETTINGS
    changed = replace(current, context=replace(current.context, budget=1))
    reads = iter((current, changed))
    monkeypatch.setattr(ev, "load_config", lambda: next(reads))
    with pytest.raises(DataError, match="SCORE_CONFIG_MISMATCH"):
        ev.score(False)
    assert not ev.SCORES.exists()


def test_unchanged_score_and_replay(scoring):
    assert ev.score(False)["digest"] == ev.score(True)["digest"]


def test_unapproved_reader_rejected(scoring, monkeypatch):
    monkeypatch.setattr(ev, "code_stamp", lambda: {"code_digest": digest("different")})
    with pytest.raises(DataError, match="WRONG_COMPARISON"):
        ev.score(False)
    assert not ev.SCORES.exists()


def test_two_order_gates_trust_only_sealed_parent():
    from deeprag.evaluation.retrieval import score_queries
    from deeprag.experiments.flow import _validate_ranking
    from deeprag.retrieval.order import RERANK, Parent

    meta, labels, scopes, [prediction], _, _ = fixture()
    chunks = {"scope": scopes["scope"]["catalog"]}
    bundle = {"queries": {"key": {"scope": "scope"}}, "scopes": scopes}
    a, b = sorted(chunks["scope"])
    ordered = ((b, .5), (a, .1))
    parent = Parent(ordered, digest(ordered))
    prediction.update(ranking=[[b, .3], [a, .3]], order_version=RERANK)

    def flow(p):
        _validate_ranking(bundle, chunks, prediction, contract=RERANK, parent=p)

    def evaluation(p):
        score_queries(meta["participants"], labels, scopes, [prediction], contract=RERANK,
                      parents={"key": p})

    for validate in (flow, evaluation):
        validate(parent)
        for bad in (None, replace(parent, checksum="forged"), replace(parent, ordered=ordered[::-1])):
            with pytest.raises(DataError):
                validate(bad)
        prediction["ranking"].reverse()
        with pytest.raises(DataError):
            validate(parent)
        prediction["ranking"].reverse()
    with pytest.raises(DataError):
        _validate_ranking(bundle, chunks, prediction)
    with pytest.raises(DataError):
        score_queries(["key"], labels, scopes, [prediction])
