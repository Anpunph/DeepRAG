"""The B02 runner must actually overlap requests while preserving the ordered A09 input."""

import asyncio
import json
import sqlite3
from dataclasses import replace

import httpcore
import httpx
import pytest

from deeprag.config import SETTINGS, Budget
from deeprag.data.contracts import DataError, canonical, digest, sample_id
from deeprag.evaluation.hotpot import diagnose, execute, export
from deeprag.experiments.smoke import catalogs
from deeprag.experiments.concurrent import run_simulation
from deeprag.experiments.simulate import DelayedResponder, compare, simulation_config, synthetic
from deeprag.generation import budget, transport
from deeprag.generation.budget import UNITS, charge, usage_of
from deeprag.generation.offline import GenerationRequest
from deeprag.generation.qwen import build_request

ZERO = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def run(folder, cfg, n, handler, create=True):
    return asyncio.run(run_simulation(folder, cfg, *synthetic(n), mock=httpx.MockTransport(handler),
                                      create=create))


def events(folder):
    db = sqlite3.connect(folder / "simulation.sqlite")
    db.row_factory = sqlite3.Row
    try:
        return [dict(x) for x in db.execute("SELECT * FROM calls ORDER BY number")]
    finally:
        db.close()


def test_switch_requires_known_profile_and_price_identity():
    model = SETTINGS.llm
    assert not model.enable_thinking
    assert (model.concurrency, model.rpm, model.tpm, model.timeout_seconds) == (10, 300, 800000, 60)
    alternate = replace(model, model="qwen3.7-flash")
    with pytest.raises(DataError, match="INVALID_MODEL_OPTIONS"):
        replace(SETTINGS, llm=alternate).validate()
    prices = replace(model.prices_cny_per_million, model=alternate.model,
                     input=.2, cached=.04, output=.8)
    cfg = replace(SETTINGS, llm=replace(alternate, prices_cny_per_million=prices))
    cfg.validate()
    req = GenerationRequest("Question?", "[T]\n[S1] test\n", ("S1",))
    assert build_request(req, cfg)["model"] == alternate.model
    assert cfg.snapshot() != SETTINGS.snapshot()
    with pytest.raises(DataError, match="MODEL_NOT_AUTHORIZED"):
        transport._check_release(cfg)
    with pytest.raises(DataError, match="UNTRUSTED"):
        replace(SETTINGS, llm=replace(model, provider="moonshot")).validate()


def test_one_session_reuses_in_memory_http11_connection(monkeypatch):
    # No TCP. Use the locked httpcore in-memory network backend below the HTTPX pool.
    connections = []
    packet = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}"

    class Memory(httpcore.AsyncMockBackend):
        async def connect_tcp(self, *args, **kwargs):
            connections.append(1)
            return await super().connect_tcp(*args, **kwargs)

    async def exercise():
        async with transport._pool(SETTINGS.llm) as pool:
            monkeypatch.setattr(pool._pool, "_network_backend", Memory([packet] * 3))
            mock = httpx.MockTransport(pool.handle_async_request)
            async with transport.chat_session(SETTINGS, mock=mock) as send:
                for _ in range(3):
                    assert (await send(b"{}")).body == b"{}"

    asyncio.run(exercise())
    assert len(connections) == 1


def test_bounded_fixed_workload(tmp_path):
    output = tmp_path / "measurements"
    metrics = asyncio.run(compare(output, count=20, delay=.08))
    assert [m["concurrency"] for m in metrics] == [1, 5, 10, 20]
    assert all(1 < m["peak"] <= m["concurrency"] for m in metrics[1:])
    assert metrics[-1]["session_seconds"] < metrics[0]["session_seconds"]
    assert all(m["wait_seconds"] == 0 and m["attempt_ms"]["n"] == 20 for m in metrics)
    assert len({m["results_sha256"] for m in metrics}) == 1
    usage = usage_of({"prompt_tokens": 800, "completion_tokens": 100, "total_tokens": 900})
    for n in (1, 5, 10, 20):
        calls = events(output / f"c{n}")
        assert len(calls) == len({x["sample"] for x in calls}) == 20
        assert sum(x["amount"] for x in calls) == 20 * charge(SETTINGS.llm, usage)
        assert sum(x["tokens"] for x in calls) == 18000
    with pytest.raises(DataError, match="INVALID_BENCHMARK_PATH"):
        asyncio.run(compare(output))


def test_out_of_order_replay_and_integrity(tmp_path):
    cfg = simulation_config(6, 3)
    order = []
    respond = DelayedResponder(0)

    async def mixed(req):
        number = int(json.loads(json.loads(req.content)["messages"][1]["content"])["question"].split()[-1][:-1])
        if number == 0:
            await asyncio.sleep(.08)
        order.append(number)
        return await respond(req)

    first = run(tmp_path, cfg, 6, mixed)
    assert order[0] != 0 and sorted(order) == list(range(6))
    assert [r["answer"] for r in first["rows"]] == list(map(str, range(6)))
    assert all(r["evidence"][0]["sent_id"] == 0 for r in first["rows"])
    raw = (tmp_path / "output/predictions.jsonl").read_bytes()
    again = run(tmp_path, cfg, 6, pytest.fail, create=False)
    assert first["rows"] == again["rows"]
    assert (tmp_path / "output/predictions.jsonl").read_bytes() == raw
    assert len(events(tmp_path)) == 6
    with pytest.raises(DataError, match="CALL_RUN_MISMATCH"):
        run(tmp_path, simulation_config(6, 2), 6, pytest.fail, create=False)
    db = sqlite3.connect(tmp_path / "simulation.sqlite")
    with db:
        db.execute("UPDATE calls SET amount=0 WHERE number=1")
    db.close()
    with pytest.raises(DataError, match="INVALID_CALL_CHECKPOINT"):
        run(tmp_path, cfg, 6, pytest.fail, create=False)


@pytest.mark.parametrize("field", ["rpm", "tpm"])
def test_rolling_budget_waits_before_dispatch(tmp_path, monkeypatch, field):
    monkeypatch.setattr(budget, "WINDOW_SECONDS", .12)
    cfg = simulation_config(2, 2)
    cfg = replace(cfg, llm=replace(cfg.llm, **{field: 1 if field == "rpm" else 2570}))
    report = run(tmp_path, cfg, 2, DelayedResponder(.01))["metrics"]
    a, b = events(tmp_path)
    assert b["started"] - a["started"] >= .119
    assert report["wait_seconds"] > 0 and report["successful"] == 2


def test_retry_backoff_reserves_each_attempt(tmp_path, monkeypatch):
    cfg = simulation_config(2, 1)
    monkeypatch.setattr("deeprag.generation.qwen.random.uniform", lambda a, b: .05)
    replies = DelayedResponder(0)

    async def limited(request):
        if not replies.seen:
            replies.seen.append("rate")
            return httpx.Response(429, json={"error": {"code": "Throttling.RateQuota"}, "usage": ZERO})
        return await replies(request)

    metrics = run(tmp_path, cfg, 2, limited)["metrics"]
    assert metrics["retries"] == 1 and metrics["attempts"] == 3 and metrics["successful"] == 2
    assert metrics["wait_seconds"] > 0
    first, retry, other = events(tmp_path)
    assert retry["started"] >= first["retry_at"] and first["amount"] == 0
    assert first["fingerprint"] == retry["fingerprint"] != other["fingerprint"]
    assert run(tmp_path, cfg, 2, pytest.fail, create=False)["metrics"] == metrics
    assert events(tmp_path) == [first, retry, other]


@pytest.mark.parametrize("status,code", [(403, "AllocationQuota.FreeTierOnly"),
                                         (429, "insufficient_quota"), (429, "Throttling.AllocationQuota")])
def test_quota_cutoff_survives_resume(tmp_path, status, code):
    cfg = simulation_config(8, 2)
    handler = DelayedResponder(.01)
    requests = []

    async def exhausted(request):
        requests.append(request.content)
        if len(requests) == 3:
            return httpx.Response(status, json={"error": {"code": code}})
        return await handler(request)

    partial = run(tmp_path, cfg, 8, exhausted)
    assert partial["metrics"]["stop"] == "FREE_QUOTA_EXHAUSTED"
    assert partial["metrics"]["successful"] >= 1
    assert 3 <= len(requests) <= 4 and len(set(requests)) == len(requests)
    assert not (tmp_path / "output").exists()
    before = events(tmp_path)
    again = run(tmp_path, cfg, 8, pytest.fail, create=False)
    assert again["rows"] == partial["rows"] and again["metrics"]["stop"] == "FREE_QUOTA_EXHAUSTED"
    assert before == events(tmp_path) and all(r["attempt"] == 1 for r in before)


def test_missing_budget_and_partial_budget(tmp_path):
    cfg = simulation_config(4, 1)
    none = tmp_path / "zero"
    none.mkdir()
    result = run(none, SETTINGS, 4, pytest.fail)
    assert result["metrics"]["stop"] == "BUDGET_EXHAUSTED" and events(none) == []
    cfg = replace(cfg, budget=Budget(1, 2570, 30478000 / UNITS))
    result = run(tmp_path, cfg, 4, DelayedResponder(.005))
    assert result["metrics"]["stop"] == "BUDGET_EXHAUSTED"
    assert [r["state"] for r in result["rows"]] == ["success"] + ["not_started"] * 3


def test_cancel_in_flight_preserves_prior_result_and_blocks_retry(tmp_path):
    cfg = simulation_config(4, 1)

    async def go():
        second = asyncio.Event()
        reply = DelayedResponder(.005)

        async def hang(request):
            if reply.seen:
                second.set()
                await asyncio.Event().wait()
            return await reply(request)

        task = asyncio.create_task(run_simulation(tmp_path, cfg, *synthetic(4),
                                                  mock=httpx.MockTransport(hang), create=True))
        await asyncio.wait_for(second.wait(), 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert [e["state"] for e in events(tmp_path)] == ["success", "reserved"]
    resumed = run(tmp_path, cfg, 4, pytest.fail, create=False)
    assert resumed["metrics"]["stop"] == "RECONCILIATION_REQUIRED"
    assert resumed["rows"][0]["answer"] == "0" and len(events(tmp_path)) == 2


def test_actual_async_timeout_and_no_real_or_final_dispatch(tmp_path):
    cfg = simulation_config(1, 1)
    cfg = replace(cfg, llm=replace(cfg.llm, timeout_seconds=1))
    bundle, rows = synthetic(1)
    with pytest.raises(DataError, match="OFFLINE_ONLY"):
        asyncio.run(run_simulation(tmp_path, cfg, bundle, rows, mock=None, create=True))
    next(iter(bundle["scopes"].values()))["spec"]["partition"] = "Final"
    with pytest.raises(DataError, match="INVALID_SCOPE"):
        asyncio.run(run_simulation(tmp_path, cfg, bundle, rows,
                                   mock=httpx.MockTransport(pytest.fail), create=True))
    outcome = run(tmp_path, cfg, 1, DelayedResponder(5))
    assert outcome["metrics"]["stop"] == "TIMEOUT"
    assert events(tmp_path)[0]["state"] == "pending"


@pytest.mark.real
def test_a07_synthetic_scoring_identical_across_schedules(tmp_path, real_root):
    # Only the previously verified official script is external. Labels stay on the scoring side.
    references = [{"original_id": f"synthetic-{i}", "sample_id": sample_id(f"synthetic-{i}"),
                   "gold": {"answer": str(i + i % 2), "supporting_facts": [["Cards", 0]]}}
                  for i in range(8)]
    bundle, _ = synthetic(8)
    catalog, = catalogs(bundle).values()
    metrics = []
    for n in (1, 5, 10, 20):
        folder = tmp_path / str(n)
        folder.mkdir()
        rows = run(folder, simulation_config(8, n), 8, DelayedResponder(.01))["rows"]
        maps = {row["sample_id"]: dict(zip(row["citations"], row["evidence"], strict=True))
                for row in rows}
        pred, gold, diagnostics = export(references, rows, maps, {k: catalog for k in maps})
        assert all(d["sp_exported"] and not d["invalid_positions"] for d in diagnostics)
        report = execute(real_root / "upstream/hotpot", pred, gold)
        assert not report["error"] and report["metrics"] == pytest.approx(diagnose(pred, gold)["macro"], abs=1e-8)
        metrics.append(report["metrics"])
    assert all(m == metrics[0] for m in metrics) and len(metrics[0]) == 12


def test_deleted_checkpoint_never_redispatched(tmp_path):
    cfg = simulation_config(2, 2)
    run(tmp_path, cfg, 2, DelayedResponder(.01))
    db = sqlite3.connect(tmp_path / "simulation.sqlite")
    with db:
        db.execute("DELETE FROM calls WHERE number=2")
    db.close()
    with pytest.raises(DataError, match="INVALID_CALL_CHECKPOINT"):
        run(tmp_path, cfg, 2, pytest.fail, create=False)


@pytest.mark.parametrize("fault", [
    "digest_only", "missing", "truncated", "missing_field", "wrong_count", "wrong_run",
    "wrong_type", "wrong_latency", "wrong_duration", "wrong_cost", "wrong_digest",
    "missing_prediction", "duplicate_sample", "link",
])
def test_invalid_published_output_is_never_reused(tmp_path, fault):
    cfg = simulation_config(2, 2)
    original = run(tmp_path, cfg, 2, DelayedResponder(0))
    before = events(tmp_path)
    directory = tmp_path / "output"
    path = directory / "metrics.json"
    metrics = original["metrics"]
    if fault == "missing":
        path.unlink()
    elif fault == "truncated":
        path.write_bytes(path.read_bytes()[:-1])
    elif fault == "link":
        path.rename(tmp_path / "copy")
        path.symlink_to(tmp_path / "copy")
    elif fault == "missing_prediction":
        (directory / "predictions.jsonl").unlink()
    elif fault == "duplicate_sample":
        (directory / "predictions.jsonl").write_bytes((canonical(original["rows"][0]) + b"\n") * 2)
    else:
        changed = {
            "digest_only": {"results_sha256": metrics["results_sha256"]},
            "missing_field": {k: v for k, v in metrics.items() if k != "retries"},
            "wrong_count": {**metrics, "successful": 1},
            "wrong_run": {**metrics, "run_sha256": "0" * 64},
            "wrong_type": {**metrics, "complete": 1},
            "wrong_latency": {**metrics, "attempt_ms": {"n": 2}},
            "wrong_duration": {**metrics, "session_seconds": metrics["session_seconds"] + 1},
            "wrong_cost": {**metrics, "nominal_cny_including_holds": 0},
            "wrong_digest": {**metrics, "results_sha256": "0" * 64},
        }[fault]
        path.write_bytes(canonical(changed))
    files = {p.name: p.read_bytes() for p in directory.iterdir()}
    with pytest.raises(DataError, match="OUTPUT_MISMATCH"):
        run(tmp_path, cfg, 2, pytest.fail, create=False)
    assert before == events(tmp_path)
    assert files == {p.name: p.read_bytes() for p in directory.iterdir()}


def test_complete_requires_run_membership_and_ledger_seal(tmp_path):
    cfg = simulation_config(3, 2)
    run(tmp_path, cfg, 3, DelayedResponder(0))
    before = events(tmp_path)
    with pytest.raises(DataError, match="CALL_RUN_MISMATCH"):
        run(tmp_path, cfg, 2, pytest.fail, create=False)
    other = tmp_path / "other"
    other.mkdir()
    elsewhere = run(other, cfg, 3, DelayedResponder(0))
    path = tmp_path / "output/metrics.json"
    saved = path.read_bytes()
    assert json.loads(saved)["results_sha256"] == elsewhere["metrics"]["results_sha256"]
    path.write_bytes(canonical(elsewhere["metrics"]))
    with pytest.raises(DataError, match="OUTPUT_MISMATCH"):
        run(tmp_path, cfg, 3, pytest.fail, create=False)
    path.write_bytes(saved)
    db = sqlite3.connect(tmp_path / "simulation.sqlite")
    try:
        with db:
            receipt = json.loads(db.execute("SELECT completion FROM run").fetchone()[0])
            assert receipt["metrics_sha256"] == digest(json.loads(saved))
            corrupted = canonical({**receipt, "metrics_sha256": "0" * 64})
            db.execute("UPDATE run SET completion=?", (corrupted,))
        with pytest.raises(DataError, match="INVALID_COMPLETION"):
            run(tmp_path, cfg, 3, pytest.fail, create=False)
        with db:
            db.execute("UPDATE run SET completion=NULL")
        with pytest.raises(DataError, match="UNSEALED_OUTPUT"):
            run(tmp_path, cfg, 3, pytest.fail, create=False)
    finally:
        db.close()
    assert before == events(tmp_path)


def test_published_files_alone_cannot_replace_checkpoint(tmp_path):
    cfg = simulation_config(1, 1)
    run(tmp_path, cfg, 1, DelayedResponder(0))
    db = tmp_path / "simulation.sqlite"
    db.rename(tmp_path / "detached")
    with pytest.raises(DataError, match="MISSING_CALL_LEDGER"):
        run(tmp_path, cfg, 1, pytest.fail, create=False)
    assert not db.exists()


def test_recompute_interrupted_publication_and_repeat_offline(tmp_path, monkeypatch):
    cfg = simulation_config(3, 2)
    captured = {}

    def interrupt(target, files):
        captured.update(files)
        raise RuntimeError("before atomic rename")

    with monkeypatch.context() as patch:
        patch.setattr("deeprag.experiments.concurrent.publish", interrupt)
        with pytest.raises(RuntimeError, match="before atomic rename"):
            run(tmp_path, cfg, 3, DelayedResponder(0))
    assert not (tmp_path / "output").exists()
    before = events(tmp_path)
    monkeypatch.setattr("deeprag.experiments.concurrent.chat_session", pytest.fail)
    monkeypatch.setattr(budget.CallLedger, "finish", pytest.fail)
    for _ in range(2):
        result = run(tmp_path, cfg, 3, pytest.fail, create=False)
        assert result["metrics"] == captured["metrics.json"]
        assert result["rows"] == captured["predictions.jsonl"]
        assert (tmp_path / "output/metrics.json").read_bytes() == canonical(result["metrics"])
        assert result["metrics"]["attempts"] == len(before) == 3
        assert events(tmp_path) == before


def test_resume_between_two_samples_preserves_committed_rows(tmp_path, monkeypatch):
    cfg = simulation_config(4, 1)
    reply = DelayedResponder(0)
    reserve = budget.CallLedger.reserve

    def interrupt(ledger, sample, fingerprint):
        if reply.seen:
            raise RuntimeError("simulated interruption before second reservation")
        return reserve(ledger, sample, fingerprint)

    with monkeypatch.context() as patch:
        patch.setattr(budget.CallLedger, "reserve", interrupt)
        with pytest.raises(ExceptionGroup) as exc:
            run(tmp_path, cfg, 4, reply)
        assert isinstance(exc.value.exceptions[0], RuntimeError)
    first, = events(tmp_path)
    resumed = run(tmp_path, cfg, 4, reply, create=False)
    assert resumed["metrics"]["successful"] == 4 and resumed["metrics"]["attempts"] == 4
    assert len(set(reply.seen)) == len(reply.seen) == 4
    assert events(tmp_path)[0] == first
    assert resumed["metrics"]["session_start"] == 1
    assert run(tmp_path, cfg, 4, pytest.fail, create=False) == resumed
