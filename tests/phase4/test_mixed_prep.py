"""Synthetic sources only. No official publication or model calls."""
import json
from dataclasses import asdict

import pytest

from deeprag.data import mixed, mixed_freeze as prep
from deeprag.data.contracts import DataError, canonical, digest, sample_id
from deeprag.evaluation.routing import load_report


def test_cross_duplicates_normalized_short_threshold_and_no_reference_leak():
    questions = ["Ａ?", "abcdefghijklmnopqrstu", "not a match 2018"]
    inputs = mixed.project({}, questions)
    external = [(sample_id("x"), "a!"), (sample_id("y"), "abcdefghijklmnopqrstuvwx")]
    result = prep.overlap(inputs, external)
    assert result == dict(mixed=3, compared=2, group_version="group-v1",
                          exact=1, near_only=1, affected=2)
    assert prep.overlap(inputs, [(sample_id("z"), "not a match 2019")])["affected"] == 0
    with pytest.raises(DataError, match="INCOMPLETE_COHORT"):
        prep.overlap(inputs, [])
    with pytest.raises(DataError, match="EMPTY_NORMALIZED"):
        prep.overlap(inputs, [("bad", "?!")])


def decisions():
    # Fixture decisions only, never an approval file.
    form = prep.review_form()
    form["reviewers"] = 1
    _, refs = mixed.synthetic()
    for row in form["decisions"]:
        label = refs.labels[row["sample_id"]]
        row.update(asdict(label), status="approved", reason="fixture")
        if label.task != "transform":
            row["answer"] = "example"
    return json.loads(canonical(form))


def test_human_review_is_complete_and_cannot_change_projection():
    form = decisions()
    original, _ = mixed.synthetic()
    row = next(r for r in form["decisions"] if r["task"] == "comparison")
    row["equivalents"] = [["multi", 2]]
    form["decisions"].reverse()
    inputs, refs = prep.reviewed(form)
    assert inputs == original and refs.labels[row["sample_id"]].equivalents == (("multi", 2),)
    row["status"] = "unresolved"
    with pytest.raises(DataError, match="UNRESOLVED_LABEL"):
        prep.reviewed(form)
    row.update(shortest=None, equivalents=[], facts=[], answer=None)
    inputs, refs = prep.reviewed(form)
    assert inputs == original and refs.labels[row["sample_id"]].shortest is None
    form["visible"]["questions"][0]["task"] = "fact"
    with pytest.raises(DataError, match="CHANGED_CANDIDATES"):
        prep.reviewed(form)


def test_publication_gates_and_pinned_roundtrip(tmp_path):
    form = decisions()
    review = tmp_path / "decision.json"
    target = tmp_path / "fixture"
    for status in ("pending", "rejected"):
        form["decisions"][0]["status"] = status
        review.write_bytes(canonical(form))
        with pytest.raises(DataError, match="REVIEW_REQUIRED"):
            prep.freeze(tmp_path, review, target)
    form = decisions()
    review.write_bytes(canonical(form))
    with pytest.raises(DataError, match="FROZEN_UNAVAILABLE"):
        prep.freeze(tmp_path, review, target)
    assert not target.exists()
    inputs, refs = prep.reviewed(form)
    audit = prep.overlap(inputs, [("external", inputs[0][0].question)])
    with pytest.raises(DataError, match="MIXED_OVERLAP"):
        prep._artifacts(form, inputs, refs, audit)
    # In-memory fixture tree only. Linux rename and the real cohort are not prerequisites.
    audit = prep.overlap(inputs, [("external", "Other question?")])
    files = prep._artifacts(form, inputs, refs, audit)
    meta = json.loads(files["manifest.json"])
    target.mkdir()
    public = target / "visible.json"
    public.write_bytes(files["visible.json"])
    public_hash = meta["files"]["visible.json"]
    assert prep.load_inputs(public, public_hash) == inputs
    assert set(json.loads(public.read_bytes())) == {"questions", "documents"}
    assert b"shortest" not in public.read_bytes() and b"fixture" not in public.read_bytes()
    for name in ("private.json", "manifest.json"):
        (target / name).write_bytes(files[name])
    assert prep.load_references(target, meta["manifest_digest"]) == refs
    with pytest.raises(DataError, match="MANIFEST_CONFLICT"):
        prep.load_references(target, "0" * 64)
    form["decisions"][0]["reason"] = "tampered"
    changed = prep._artifacts(form, inputs, refs, audit)
    (target / "private.json").write_bytes(changed["private.json"])
    with pytest.raises(DataError, match="ARTIFACT_CONFLICT"):
        prep.load_references(target, meta["manifest_digest"])
    public.write_bytes(b"{}")
    with pytest.raises(DataError, match="CHANGED_CANDIDATES"):
        prep.load_inputs(public, public_hash)


def test_result_roundtrip_extra_evidence_costs_and_fixed_denominators(tmp_path):
    questions, refs = mixed.build({"A": ("First.",), "B": ("Second.",)}, [
        ("Bridge?", mixed.Label("bridge", ("multi", 2), (("A", 0), ("B", 0)), answer="Harbor")),
        ("Fact?", mixed.Label("fact", ("single", 1), (("A", 0),), answer="East")),
        ("Pending?", mixed.Label("comparison", None))])
    rows = []
    for q, chunks in questions:
        scope = dict(protocol="Mixed", split="Mixed", owner=q.sample_id, catalog=refs.catalog)
        trial = dict(item=asdict(q), scope=scope, arm="e6_natural")
        costs = {s: dict(requests=1, tokens=5, pairs=0, nominal=10)
                 for s in ("llm", "embedding", "reranker")}
        row = dict(trial=trial, result=None, error="TIMEOUT", costs=costs)
        if q.question == "Bridge?":
            hops = [dict(hop=i, reranked=[[c.chunk_id, 1.]], chunks={c.chunk_id: c.visible()})
                    for i, c in enumerate(chunks, 1)]
            pred = dict(sample_id=q.sample_id, mode="mock", answer="The Harbor.")
            result = dict(trial=trial, prediction=pred, route="multi", completed=2,
                          planned=2, traces=hops, packed={"mapping": {}})
            row.update(error=None, result=result)
        rows.append(row)
    data = dict(ids=[q.sample_id for q, _ in questions], samples=rows, comparison="e6",
                mode="mock", run="synthetic")
    path = tmp_path / "bundle.json"
    path.write_bytes(canonical(data))
    arm = load_report(path, digest(data), refs)["arms"]["e6_natural"]
    assert arm["technical_failures"] == 2 and arm["unresolved"] == 1
    assert arm["additional_hit"] == dict(count=1, n=1, rate=1)
    assert arm["answer_em"] == arm["acceptable_path"] == dict(count=1, n=2, rate=.5)
    assert arm["answer_f1"] == dict(n=2, mean=.5)
    assert arm["costs"]["llm"]["requests"] == 3 and arm["nominal_cny"] == 90 / 10**10
    with pytest.raises(DataError, match="ARTIFACT_MISMATCH"):
        load_report(path, "0" * 64, refs)
    hops[0]["reranked"][0][0] = "foreign"
    path.write_bytes(canonical(data))
    with pytest.raises(DataError, match="WRONG_EVIDENCE"):
        load_report(path, digest(data), refs)


def test_live_projection_and_two_sealed_batches(tmp_path, monkeypatch):
    from test_routing import sample

    from deeprag.evaluation.routing import ARMS
    from deeprag.experiments import mixed as adapter, mixed_live

    form = decisions()
    inputs, refs = prep.reviewed(form)
    monkeypatch.setattr(adapter, "FROZEN", tmp_path / "frozen")
    monkeypatch.setattr(mixed_live, "WORK", tmp_path)
    adapter.FROZEN.mkdir()
    (adapter.FROZEN / "visible.json").write_bytes(canonical(form["visible"]))
    assert adapter.live_inputs() == inputs  # No private side or manifest on the inference host.

    checksums = []
    for comparison in mixed_live.BATCHES:
        rows = []
        for arm in ARMS[comparison]:
            for q, chunks in inputs:
                route = "multi" if arm == "e5_natural" else "single"
                if q.question.startswith("Uppercase: ") and arm.startswith("e6"):
                    route = "direct"
                if arm == "e6_v2_natural" and q == inputs[0][0]:
                    route = "failure"
                row = sample(q, refs, route, int(route != "direct"), arm)
                row["trial"].update(backend="lite", meter="pinned")
                row.update(costs={s: dict(requests=1, tokens=4, pairs=0, nominal=10 if s == "llm" else 0)
                                  for s in ("llm", "embedding", "reranker")}, hits=0, retries=0)
                if result := row["result"]:
                    result["prediction"]["mode"] = "online"
                    if result["traces"]:
                        result["traces"] = [dict(hop=1, reranked=[], chunks={})]
                        result["prediction"]["answer"] = "example"
                rows.append(row)
        data = dict(run=mixed_live._run_id(comparison), ids=[q.sample_id for q, _ in inputs],
                    samples=rows[::-1], mode="online", profile=dict(mode="online"), comparison=comparison)
        path = tmp_path / (comparison + ".json")
        path.write_bytes(canonical(data))
        checksums.append(digest(data))

    audit = prep.overlap(inputs, [("external", "Other question?")])
    files = prep._artifacts(form, inputs, refs, audit)
    for name, blob in files.items():
        (adapter.FROZEN / name).write_bytes(blob)
    monkeypatch.setattr(adapter, "MANIFEST_DIGEST", json.loads(files["manifest.json"])["manifest_digest"])
    summary = mixed_live._reports(checksums)["summary.json"]
    assert summary["inference"]["trials"] == 40
    assert summary["inference"]["failures"] == 1
    assert summary["inference"]["services"]["llm"]["requests"] == 40
    assert summary["inference"]["nominal_cny"] == 400 / 10**10
    base = summary["batches"]["adaptive_natural"]["arms"]["e6_natural"]
    assert base["first_route_accuracy"] == dict(n=8, count=6, rate=.75)
    assert base["answer_f1"] == dict(n=6, mean=1)
    assert base["transform_exact"]["count"] == 2 and not base["evidence_complete"]["count"]
    paired = summary["batches"]["adaptive_natural"]["paired"]
    assert paired["e6_minus_e4"]["metrics"]["acceptable_path"]["delta"] == .25
    assert paired["e6_minus_e5"]["metrics"]["first_route_accuracy"]["delta"] == .5
    assert summary["batches"]["e6_v2_natural"]["paired"]["n"] == 8
    result = next(r["result"] for r in rows if r["result"])
    result["prediction"]["mode"] = "mock"
    path.write_bytes(canonical(data))
    with pytest.raises(DataError, match="INVALID_COMPARISON"):
        load_report(path, digest(data), refs)
