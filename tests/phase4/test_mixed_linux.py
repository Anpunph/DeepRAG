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
