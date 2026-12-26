"""End-to-end tests use only Smoke. Keep the original experiment and snapshot read-only."""

import json
from collections import Counter

import pytest

from deeprag.data.contracts import DataError
from deeprag.experiments import flow, phase1a, smoke
from deeprag.experiments.ledger import read_json
from deeprag.experiments.phase1a import action


def lines(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()]


@pytest.mark.real
@pytest.mark.parametrize("protocol", ["Distractor", "Pooled"])
def test_smoke_baseline_mock_and_replay(real_root, tmp_path, monkeypatch, protocol):
    # Redirect only the new runs. Original A03/A06 files are read in place.
    def location(root, name):
        return tmp_path / "runs" / name

    for module in (smoke, phase1a, flow):
        monkeypatch.setattr(module, "path_for", location)

    def run(name, command, **kwargs):
        return action(real_root, name, command, **kwargs)

    partial = run("r", "new", mode="retrieval_only", protocol=protocol, limit=7)
    assert partial["states"] == {"pending": 13, "success": 7}
    with pytest.raises(DataError, match="RUN_EXISTS"):
        run("r", "new", mode="retrieval_only", protocol=protocol)
    with pytest.raises(DataError, match="MISSING_OUTPUT"):
        run("r", "score")
    with pytest.raises(DataError, match="RUN_MISMATCH"):
        run("r", "resume", mode="mock")
    other = "Pooled" if protocol == "Distractor" else "Distractor"
    with pytest.raises(DataError, match="RUN_MISMATCH"):
        run("r", "resume", protocol=other)
    assert run("r", "resume")["states"] == {"success": 20}
    assert run("r", "score")["attempts"] == 20
    retrieval = location(real_root, "r")
    legacy = real_root / "runs/bm25-v1"
    original = legacy / "Smoke" / protocol
    baseline = read_json(original / "manifest.json")
    current = read_json(retrieval / "manifest.json")
    assert current["indices"] == {v: s["index_version"] for v, s in baseline["scopes"].items()}
    assert current["participants"] == baseline["participants"]
    bundle = read_json(retrieval / "inputs.json")
    assert read_json(original / "catalogs.json") == {
        v: s["chunks"] for v, s in bundle["scopes"].items()}
    old_rows = lines(original / "predictions.jsonl")
    rows = lines(retrieval / "output/predictions.jsonl")
    for a, b in zip(rows, old_rows, strict=True):
        assert all(a[k] == b[k] for k in ("sample_id", "ranking", "index_version", "corpus_version"))
    expected = read_json(legacy / "evaluation/Smoke" / protocol / "metrics.json")
    actual = read_json(retrieval / "evaluation/metrics.json")
    assert all(v == expected[k] for k, v in actual.items() if k != "mode")
    with pytest.raises(DataError, match="RUN_MISMATCH"):
        run("m", "new", mode="mock", protocol=other, source="r")
    run("m", "new", mode="mock", protocol=protocol, source="r", limit=7)
    assert run("m", "resume")["attempts"] == 20
    assert run("m", "score")["states"] == {"success": 20}
    mock = location(real_root, "m")
    results = lines(mock / "output/predictions.jsonl")
    assert Counter(r["mode"] for r in results) == {"mock": 20}
    for row in results:
        assert row["packing"]["used"] <= row["packing"]["budget"]
        assert set(row["prediction"]["citations"]) <= set(row["mapping"])
        assert not row["response"]["calls"]
    assert len(read_json(mock / "evaluation/metrics.json")["official"]) == 12
    stats = read_json(mock / "evaluation/diagnostic.json")["packing"]
    assert stats["n"] == len(stats["rows"]) == len(results)
    assert [r["sample_id"] for r in stats["rows"]] == current["participants"]
    assert all(r["kept"] <= r["retrieved"] <= r["gold"] for r in stats["rows"])
    assert stats["complete"] <= actual["at"]["10"]["complete"]
    assert all(d["sp_exported"] and not d["invalid_positions"]
               for d in lines(mock / "evaluation/citations.jsonl"))

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected retrieval or generation")

    monkeypatch.setattr(flow, "Channel", forbidden)
    for name in ("r", "m"):
        assert run(name, "resume")["attempts"] == 20
        assert run(name, "replay")["mode"] == "replay"
    output = retrieval / "output/predictions.jsonl"
    output.write_bytes(b"broken")
    with pytest.raises(DataError, match="OUTPUT_MISMATCH"):
        run("m", "replay")
    assert output.read_bytes() == b"broken"
