"""No external data, dispatch or index construction. All comparisons use frozen scores."""
from dataclasses import replace

import pytest

from deeprag.data.contracts import DataError, digest
from deeprag.evaluation import depth, lexical
from deeprag.evaluation.evidence import (
    Board, Stages, diagnose, edge, first_hits, minimum_budget, packing_audit, summarize, visible,
)
from deeprag.evaluation.hybrid import tier
from deeprag.evaluation.index import Measurements, SearchResult, compare_index
from deeprag.evaluation.retrieval import Reference
from deeprag.experiments.diagnostic_sources import CONFIGS, config
from deeprag.experiments.diagnostics import _cross_protocol
from deeprag.generation.offline import QuestionInput, pack
from deeprag.retrieval.bm25 import Hit
from deeprag.retrieval.chunks import Chunk
from deeprag.retrieval.hybrid import fuse
from deeprag.retrieval.order import Parent

ITEM = QuestionInput("test", "Which person?")


def chunk(key, text="x", doc=None, position=0):
    return Chunk(doc or key, "t", (position,), (text,), key)


def board(keys, full=False):
    return Board(ITEM.sample_id, "scope", [[k, 1 / i] for i, k in enumerate(keys, 1)], full)


def sample():
    boards = {"E1": board("a", True), "E2": board("bc", True), "E3": board("abc"),
              "E4": board("bac")}
    ordered = tuple(map(tuple, boards["E3"].rows))
    stages = Stages(ITEM, "scope", {k: chunk(k) for k in "abcd"}, boards,
                    list("abc"), Parent(ordered, digest(ordered)))
    return stages, Reference(frozenset({("a", 0), ("b", 0)}), frozenset("ab"))


def test_union_transitions_and_empty_strata():
    s, ref = sample()
    row = diagnose(s, ref)
    assert row["edges"]["bm25-union"]["counts"] == [1, 1, 0]
    assert row["edges"]["dense-union"]["gain"]
    assert row["nodes"]["pool"]["recall"] == 1
    assert row["lanes"]["E1"]["tier"] == "no_match"
    assert row["lanes"]["E3"]["last"] == 2
    assert row["lanes"]["E4"]["cause"] == "complete"
    assert summarize([row])["strata"]["E4"]["4-5"]["loss_rate"] is None
    with pytest.raises(DataError):
        edge(set(), {1}, {1}, True)
    with pytest.raises(DataError):
        summarize([row, row])
    with pytest.raises(DataError):
        summarize([])


@pytest.mark.parametrize("error", ["duplicate", "wrong_scope", "missing", "unpaired", "outside", "permutation"])
def test_invalid_stages(error):
    s, ref = sample()
    b = s.boards["E4"]
    if error == "missing":
        del s.boards["E2"]
    elif error == "wrong_scope":
        s.boards["E4"] = replace(b, scope="other")
    elif error == "unpaired":
        s.boards["E3"] = replace(b, sample="other")
    else:
        s.boards["E4"] = board({"duplicate": "aba", "outside": "abz", "permutation": "abd"}[error])
    with pytest.raises(DataError):
        diagnose(s, ref)


def test_missing_versus_truncation_and_errors():
    s, ref = sample()
    single = replace(ref, sentences=frozenset({("d", 0)}))
    result = diagnose(s, single)
    assert result["lanes"]["E1"]["tier"] == "no_match"
    assert result["lanes"]["E3"]["tier"] == "unknown"
    assert result["lanes"]["E3"]["cause"] == "recall"
    assert result["edges"]["bm25-union"]["retention"] is None
    assert diagnose(s, replace(ref, sentences=frozenset({("z", 0)})))["lanes"]["E4"]["tier"] == "corpus"
    with pytest.raises(DataError):
        diagnose(s, replace(ref, sentences=frozenset()))
    s.boards["E4"] = replace(board(""), error="timeout")
    assert diagnose(s, ref)["lanes"]["E4"]["cause"] == "technical"
    s.boards["E1"] = replace(board(""), error="failed")
    assert diagnose(s, ref)["cause"] == "technical"
    with pytest.raises(DataError):
        summarize([diagnose(s, ref)])
    with pytest.raises(DataError):
        _cross_protocol([{"sample": "a"}], [{"sample": "b"}])


def test_real_cut_and_parent_upper_bound():
    s, ref = sample()
    ids = [str(i) for i in range(51)]
    s.boards.update(E1=board(ids[:50]), E2=board(ids[1:]), E3=board(ids[:50]), E4=board(ids[:50]))
    parent = tuple(map(tuple, s.boards["E3"].rows))
    s = replace(s, catalog={k: chunk(k) for k in ids}, union=ids, parent=Parent(parent, digest(parent)))
    row = diagnose(s, replace(ref, sentences=frozenset({("50", 0)})))
    assert row["edges"]["union-pool"]["counts"] == [0, 0, 1]
    assert row["lanes"]["E4"]["cause"] == "cut"
    assert row["lanes"]["E4"]["tier"] == "unknown"


def test_repeated_sentences_and_non_monotone_budget():
    a, b, c = chunk("a", "verylong"), chunk("b", "g"), chunk("c", "g", doc="b")
    hits = [a, b, c]
    ref = Reference(frozenset({("b", 0)}), frozenset({"b", "c"}))
    assert first_hits(hits, ref) == {("b", 0): 2}
    assert [bool(ref.sentences <= visible(pack(ITEM, hits, budget=n))) for n in (10, 11, 18, 29)] == [
        False, True, False, True]
    assert minimum_budget(ITEM, hits, ref) == 11
    actual = pack(ITEM, hits, budget=18)
    report = packing_audit(ITEM, hits, ref, actual)
    assert report["gap"] == -7 and report["facts"][0]["remaining"] == 0
    assert report["facts"][0]["skip"] == "BUDGET"
    assert report["costs"] == dict(other=8, gold=0, title=1, markers=4, format=3, delimiters=2)
    assert minimum_budget(ITEM, [chunk("b", " ")], ref) is None
    assert visible(pack(ITEM, hits)) == {("a", 0), ("b", 0)}


def test_rank_and_budget_causes():
    s, ref = sample()
    s.catalog["a"] = chunk("a", "a" * 1202)
    audit = diagnose(s, ref)["lanes"]["E4"]["audit"]
    assert audit["minimum"] == 1223 and audit["gap"] == 23
    assert [tier(x, False) for x in (3, 4, 6, 10, 11)] == ["1-3", "4-5", "6-10", "6-10", ">10"]


def test_terms_coverage_targets_and_ambiguity():
    lex = lexical.Lexicon({"red": .2, "rose": 1, "2001": 5}, 1, .2)
    target = lexical.targets("Which red Red Rose 2001 07 07?", ["rose"], lex)
    assert target["names"] == target["entities"] == {("red", "rose")}
    assert target["numbers"] == {"07", "2001"} and target["years"] == {"2001"}
    assert target["high_idf"] == {"rose", "2001"} and target["oov"] == {"which", "07"}
    row = lexical.coverage(target, ["red", "ROSE, 2001"])
    assert row["numbers"]["rate"] == .5 and row["entities"]["rate"] == 0
    assert row["evidence"]["rate"] == 1
    assert lexical.coverage(target, ["Red Rose"])["entities"]["rate"] == 1
    assert lexical.match_type({"red"}, chunk("x", "red"), lex) == "weak"
    assert lexical.match_type({"rose"}, chunk("x", "red"), lex) == "none"
    assert lexical.match_type({"rose"}, chunk("x", "rose"), lex) == "other"
    assert lexical.lexicon({}, digest({})).high is None
    with pytest.raises(DataError):
        lexical.lexicon({}, "other")
    missing = lexical.coverage({"query": set()}, [])
    assert lexical.aggregate([missing])["query"]["mean"] is None
    c = chunk("a", "note")
    blocks = lexical.packed_blocks({"a": c}, pack(ITEM, [c]))
    assert blocks == ["t note"] and "S1" not in blocks


def test_depth_axes_exhaustion_and_isolation():
    def hits(ids):
        return [Hit(k, k, i, 1 / i, "s", "v", "text", (0,)) for i, k in enumerate(ids, 1)]

    left, right = hits("ab"), hits("bc")
    base = fuse(left, right, 60, 50)
    cfg = config()
    cases = depth.prefixes(left, right, base, cfg, (True, True))
    assert len(cases) == 10 and cases["Pool-100"]["actual"] == [2, 2, 3]
    assert all(sum(x != 50 for x in r["requested"]) == (k != "Baseline") for k, r in cases.items())
    assert cases["Baseline"]["duplicate_rate"] == .25
    with pytest.raises(DataError):
        depth.prefixes(left, right, base, cfg, (False, True))
    s, ref = sample()
    scores = depth.score_depth(cases, s.catalog, ITEM, ref)
    assert depth.summarize_depth([scores])["Dense-10"]["short"] == [1, 1, 1]
    assert all("E4" not in r for r in scores.values())


@pytest.mark.parametrize("bad", ["top_k: 1", "budget: 1", "max_requests: 1", "mode: online"])
def test_no_experiment_drift(tmp_path, bad):
    data = (CONFIGS / "diagnostics.yaml").read_text()
    field = bad.split(":")[0]
    (tmp_path / "diagnostics.yaml").write_text("\n".join(
        bad if x.startswith(field + ":") else x for x in data.splitlines()))
    with pytest.raises(DataError):
        config(tmp_path)


def flat():
    exact = SearchResult("vectors-query-scope", [["a", .9], ["b", .8], ["c", .8]])
    measure = Measurements(2, 1024, {"a": {1}, "b": {2}, "c": {2}}, frozenset({1, 2}), {})
    return exact, measure


def test_index_tie_and_independent_recall():
    exact, m = flat()
    report = compare_index(exact, exact, m)
    assert report["boundary_tie"] and report["neighbor_recall"] == 1
    graph = replace(exact, ranking=[["a", .9], ["c", .8]], kind="HNSW")
    g = replace(m, params=dict(M=16, efConstruction=64, efSearch=8))
    stats = compare_index(exact, graph, g)
    assert stats["neighbor_recall"] == .5 and stats["candidate"]["complete"]
    stats = compare_index(exact, graph, replace(g, eligible={"a": {1}, "b": {2}, "c": set()}))
    assert stats["neighbor_recall"] == .5 and stats["candidate"]["evidence_recall"] == .5
    assert not stats["candidate"]["complete"]
    empty = replace(exact, ranking=[])
    assert compare_index(empty, empty, replace(m, eligible={}))["neighbor_recall"] is None
    assert compare_index(exact, exact, replace(m, k=10))["limit"] == 3


@pytest.mark.parametrize("flag", ["built", "restart_consistent", "resources_ok"])
def test_operational_failures_preserve_flat(flag):
    exact, m = flat()
    report = compare_index(exact, replace(exact, ranking=[]), replace(m, **{flag: False}))
    assert report["error"] == flag and report["fallback"] == "FLAT"
    assert report["neighbor_recall"] is None and report["candidate"] is None


@pytest.mark.parametrize("kind,params", [
    ("HNSW", dict(M=16, efConstruction=64, efSearch=1)),
    ("IVF_FLAT", dict(nlist=4, nprobe=5)),
    ("IVF_FLAT", dict(nlist=512, nprobe=1)),
    ("IVF_PQ", dict(nlist=16, nprobe=2, m=4, nbits=9)),
    ("IVF_PQ", dict(nlist=16, nprobe=2, m=3, nbits=8)),
    ("unknown", {}), ("FLAT", dict(nprobe=1))])
def test_invalid_index_configuration(kind, params):
    exact, m = flat()
    with pytest.raises(DataError):
        compare_index(exact, replace(exact, kind=kind), replace(m, training_size=256, params=params))


def test_filter_and_vector_identity():
    exact, m = flat()
    for bad in (replace(exact, identity="other"), replace(exact, ranking=[["b", 2], ["x", 1]]),
                replace(exact, ranking=[["a", 2], ["a", 1]]), replace(exact, ranking=[["a", 2]])):
        with pytest.raises(DataError):
            compare_index(exact, bad, m)


def test_no_production_dependency_on_diagnostics():
    import ast
    from pathlib import Path
    from deeprag.experiments.benchmark import PROJECT

    root = PROJECT / "src/deeprag"
    for module in [*Path(root / "retrieval").glob("*.py"), root / "experiments/hybrid_run.py"]:
        tree = ast.parse(module.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not any(k in (node.module or "") for k in ("diagnostic", "evaluation"))
            if isinstance(node, ast.Constant):
                assert node.value not in ("facts", "supporting_facts", "gold", "answer", "labels")
