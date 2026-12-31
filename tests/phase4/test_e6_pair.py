"""No live services, data assets or index creation."""
import sys

import pytest

from deeprag.data.contracts import DataError, canonical, digest
from deeprag.data.models import Document
from deeprag.evaluation.e6_pair import summarize, usage
from deeprag.experiments.e6_pair import BATCHES, _cases, _collections, _development_refs, batch_budget
from deeprag.generation.budget import UNITS


def test_development_refs_verify_answers_against_pinned_manifest(tmp_path):
    view = "private/Development/evaluation.json"
    path = tmp_path / view
    path.parent.mkdir(parents=True)
    docs = "visible/Development/documents.json"
    documents = [Document("A", ("Text",)).visible()]
    (tmp_path / docs).parent.mkdir(parents=True)
    (tmp_path / docs).write_bytes(canonical(documents))
    refs = [dict(sample_id="a", document_ids=[documents[0]["document_id"]],
                 gold=dict(answer="before", supporting_facts=[["A", 0]]))]
    manifest = {"files": {view: digest(refs), docs: digest(documents)}}
    pinned = digest(manifest)
    (tmp_path / "manifest.json").write_bytes(canonical(manifest))
    path.write_bytes(canonical(refs))
    row, = _development_refs(tmp_path, pinned)
    assert row.pop("support")[0][1:] == (0, "Text") and row == refs[0]
    (tmp_path / docs).write_bytes(canonical([]))
    with pytest.raises(DataError, match="CORRUPT_ARTIFACT"):
        _development_refs(tmp_path, pinned)
    (tmp_path / docs).write_bytes(canonical(documents))

    refs[0]["gold"]["answer"] = "after"
    path.write_bytes(canonical(refs))
    with pytest.raises(DataError, match="CORRUPT_ARTIFACT"):
        _development_refs(tmp_path, pinned)

    manifest["files"][view] = digest(refs)
    (tmp_path / "manifest.json").write_bytes(canonical(manifest))
    with pytest.raises(DataError, match="CORRUPT_ARTIFACT"):
        _development_refs(tmp_path, pinned)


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


def test_collections_use_existing_lite_scope_without_historical_answers():
    names = ["c_" + digest(i) for i in range(3)]
    scopes = [digest("shared"), digest("individual"), digest("shared")]

    class Client:
        def list_collections(self):
            return [*names, "unrelated"]

        def query(self, name, *, filter, output_fields, limit):
            assert output_fields == ["corpus_version"]
            return [{"corpus_version": scopes[names.index(name)]}]

    assert _collections(Client()) == {scopes[0]: [names[0], names[2]], scopes[1]: [names[1]]}


@pytest.mark.skipif(sys.platform != "linux", reason="Uses the live runner's fcntl-backed budget types")
def test_four_batches_use_runner_quotas():
    from deeprag.multihop.ledger import quota

    budgets = []
    for _, comparison in BATCHES.values():
        budget = batch_budget(comparison, 100, 3600)
        budget.validate()
        budgets.append(budget)
        baseline = comparison.replace("_v2_", "_")
        assert budget.arms[comparison] == budget.arms[baseline] == quota(baseline, "all").times(100)
        assert budget.total == budget.arms[baseline].times(2)
        assert budget.services["llm"] == quota(baseline, "llm").times(200)
        assert budget.arms["e5_natural"].requests == 0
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
        args = ([(trial.item, chunks)], "Distractor")
        paths = (reader, assets / "p201-1uBAJHD4/tokenizer.json", assets / "p204-tJRCwI9G/tokenizer.json")
        [(case, resources)] = _cases(*args, profile, *paths)
        case.validate(resources.index, profile)
        assert not reader.build and resources.meter == case.meter == "pinned"
        assert index.name in reader.ready
        with pytest.raises(DataError, match="UNPROVEN_SPACE"):
            _cases(*args, live_profile("changed", "rank"), *paths)
