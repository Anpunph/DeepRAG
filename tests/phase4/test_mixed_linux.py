"""Real E4/E5/E6 code paths with in-memory HTTP and temporary synthetic indices."""
import asyncio
import json
import sys

import pytest

from deeprag.data.contracts import DataError
from deeprag.data.mixed import synthetic
from deeprag.evaluation.routing import load_report
from deeprag.experiments.mixed import mock_bundle, mock_cases


def mock_transport():
    from test_multihop import Fake
    from test_planning import envelope

    def completions(path, data, number):
        if path != "completions":
            return None  # Reuse the embedding and reranking fixtures.
        user = json.loads(data["messages"][1]["content"])
        if data["response_format"]["json_schema"]["name"] == "plan_v2":
            assert set(user) == {"question"}
            lookup = dict(raw=user["question"], rewrite=user["question"])
            return envelope(dict(kind="simple", subjects=[], relation="none",
                                 first=lookup, second=lookup))
        assert set(user) == {"question", "evidence"}
        return envelope(dict(answer="mock", citations=["S1"]))

    return Fake(fail=completions).transport


@pytest.mark.skipif(sys.platform != "linux", reason="Linux ledger (fcntl) and BM25 worker pipes")
@pytest.mark.parametrize("comparison", ["adaptive_natural", "e6_v2_natural"])
def test_mixed_mock_arms_and_offline_readback(tmp_path, monkeypatch, comparison):
    from deeprag.multihop import Budget, ledger, profile
    from deeprag.multihop.experiment import preflight

    monkeypatch.setattr(ledger, "REGISTRY", tmp_path / "registry")
    inputs, refs = synthetic()
    ids = [item.sample_id for item, _ in inputs]
    paired = comparison == "e6_v2_natural"
    budget = Budget.synthetic((2 if paired else 3) * len(ids))
    with pytest.raises(DataError, match="MOCK_REQUIRED"):
        preflight("mixed", mock_cases(inputs), ids, comparison, budget, deployment=profile())
    bundle = asyncio.run(mock_bundle(inputs, "mixed", comparison, mock_transport()))
    path = tmp_path / "mixed.json"
    bundle.save(path)
    report = load_report(path, bundle.checksum, refs)
    arms = report["arms"]
    assert set(arms) == ({"e6_natural", comparison} if paired else
                         {"e4_natural", "e5_natural", "e6_natural"})
    for arm in arms.values():
        assert [row["sample_id"] for row in arm["rows"]] == ids
        assert arm["technical_failures"] == 0
        assert arm["costs"]["embedding"]["requests"] > 0
    assert arms["e6_natural"]["transform_exact"] == dict(count=2, n=2, rate=1)
    assert arms["e6_natural"]["rounds"]["histogram"]["0"] == 2
    if paired:
        assert report["paired"]["n"] == len(ids)
        assert arms[comparison]["transform_exact"]["count"] == 2
        assert arms[comparison]["planning_skipped"] == 2
        assert arms["e6_natural"]["planning_skipped"] == 0
    else:
        assert arms["e4_natural"]["rounds"]["histogram"]["1"] == len(ids)
        assert arms["e5_natural"]["confusion"]["direct"]["multi"] == 2


@pytest.mark.skipif(sys.platform != "linux", reason="Milvus Lite, fcntl and pinned tokenizers on Linux")
def test_live_batches_with_offline_transport(tmp_path, monkeypatch, real_root):
    from types import SimpleNamespace

    import httpx
    import numpy as np

    from deeprag.data.contracts import canonical
    from deeprag.data.mixed_freeze import review_form
    from deeprag.experiments import mixed, mixed_live
    from deeprag.generation import transport
    from deeprag.multihop import Bundle, experiment, ledger

    work = tmp_path / "live"
    monkeypatch.setattr(mixed, "FROZEN", tmp_path)
    monkeypatch.setattr(mixed_live, "WORK", work)
    monkeypatch.setattr(ledger, "REGISTRY", tmp_path / "registry")
    (tmp_path / "visible.json").write_bytes(canonical(review_form()["visible"]))
    inputs = mixed.live_inputs()
    calls = []
    mock = mock_transport()

    def documents(request):
        data = json.loads(request.content)
        assert data["input"] == [c.text for c in inputs[0][1]]
        calls.append("documents")
        vectors = np.eye(len(data["input"]), 1024).tolist()
        return httpx.Response(200, json=dict(model=data["model"], usage={"total_tokens": 60},
                                            data=[dict(index=i, embedding=v) for i, v in enumerate(vectors)]))

    async def send(self, request, **kwargs):
        assert request.headers.pop("Authorization") == "Bearer fixture"
        calls.append(request.url.path)
        return await mock.handle_async_request(request)

    monkeypatch.setattr(transport, "_pool", lambda *a, **kw: httpx.MockTransport(documents))
    monkeypatch.setattr(experiment, "_key", lambda service: "fixture")
    monkeypatch.setattr(experiment._LiveClient, "send", send)
    assets = real_root / "acceptance"
    args = SimpleNamespace(action="plan-index", lite=work, embedding_revision="enc", rerank_revision="rank",
                           encoder=assets / "p201-1uBAJHD4/tokenizer.json",
                           scorer=assets / "p204-tJRCwI9G/tokenizer.json",
                           seconds=900, confirmed_free_data=True)
    assert mixed_live._index(args)["requests"] == 1 and not calls
    args.action = "index"
    with monkeypatch.context() as m:
        def missing_key(service):
            raise DataError("INVALID_CREDENTIAL")

        m.setattr(experiment, "_key", missing_key)
        with pytest.raises(DataError, match="INVALID_CREDENTIAL"):
            mixed_live._index(args)
        assert not (work / "started").exists() and not (work / "vectors.sqlite").exists()
    built = mixed_live._index(args)
    with monkeypatch.context() as m:
        m.setattr(experiment, "_key", pytest.fail)
        assert built["tokens"] == 60 and mixed_live._index(args) == built
    assert calls == ["documents"]

    for comparison, trials, pairs in (("adaptive_natural", 24, 4000), ("e6_v2_natural", 16, 3200)):
        args.batch, args.action = comparison, "plan"
        params = dict(split="Mixed", protocol="Mixed", comparison=comparison,
                      run=mixed_live._run_id(comparison), work=work)
        before = len(calls)
        plan = mixed_live.prepare_or_run(args, **params)
        assert plan["budget"]["total"]["pairs"] == pairs
        args.action, args.approved_binding = "run", "0" * 64
        with pytest.raises(DataError, match="ONLINE_NOT_AUTHORIZED"):
            mixed_live.prepare_or_run(args, **params)
        assert len(calls) == before
        args.approved_binding = plan["binding"]
        if comparison == "adaptive_natural":
            # Simulate a local interruption after all sample journals settled, before export.
            with monkeypatch.context() as m:
                def interrupt(self, path):
                    raise InterruptedError

                m.setattr(Bundle, "save", interrupt)
                with pytest.raises(InterruptedError):
                    mixed_live.prepare_or_run(args, **params)
            settled = len(calls)
        sealed = mixed_live.prepare_or_run(args, **params)
        if comparison == "adaptive_natural":
            assert len(calls) == settled
        assert len(calls) > before
        report = load_report(work / (comparison + ".json"), sealed["checksum"], synthetic()[1])
        assert report["mode"] == "online" and sum(a["n"] for a in report["arms"].values()) == trials
        assert not any(a["technical_failures"] for a in report["arms"].values())
        assert report["arms"]["e6_natural"]["transform_exact"]["count"] == 2
        with pytest.raises(DataError, match="ALREADY_SEALED_USE_REPLAY"):
            mixed_live.prepare_or_run(args, **params)
