"""One paired B04 authorization. B05 scoring and replay cannot open a live session."""
import argparse
import asyncio
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from deeprag.config import B03_ROOT, B04_RUN, B04_SCOPE, BatchApproval, b04_config
from deeprag.data.contracts import DataError, canonical, digest, outside_repo
from deeprag.data.freeze import _rename_once
from deeprag.generation.budget import BLOCKING, CallLedger
from deeprag.generation.qwen import QwenAdapter
from deeprag.generation.transport import chat_session

from .batch_plan import BASE, PROTOCOLS, Plan, preflight, report, source_files
from .batch_score import efficiency, pair, score
from .benchmark import PROJECT, code_stamp
from .ledger import TERMINAL, exclusive, publish, read_json
from .retrieval import _encode
from .smoke import path_for


def _verify(folder: Path, files: dict, *, create: bool = False) -> None:
    if outside_repo(folder) != folder or folder.is_symlink():
        raise DataError("INVALID_RUN_PATH")
    if create and not folder.exists():
        publish(folder, files)
    if (not folder.is_dir() or {p.name for p in folder.iterdir()} != files.keys()
            or any(p.is_symlink() or not p.is_file() or p.read_bytes() != _encode(p.name, files[p.name])
                   for p in folder.iterdir())):
        raise DataError("OUTPUT_MISMATCH")


def _initialize(folder: Path, manifest: dict, plans: list[Plan], stamp: dict) -> None:
    # A separate anchor prevents moving a run directory from silently renewing a grant.
    anchor = folder.with_suffix(".started")
    if folder.exists() or anchor.exists():
        raise DataError("BATCH_EXISTS")
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".batch-") as temp:
        stage = Path(temp)
        for name, content in source_files(manifest).items():
            path = stage / "source" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        for p in plans:
            path = stage / p.protocol
            path.mkdir()
            (path / "manifest.json").write_bytes(canonical(p.manifest))
        run = {"plan": manifest, "stamp": stamp, "started": time.time()}
        (stage / "manifest.json").write_bytes(canonical(run))
        with anchor.open("xb") as output:
            output.write(canonical({"run_sha256": digest(run)}))
        _rename_once(stage, folder)


def _open(folder: Path, manifest: dict, plans: list[Plan], requests: dict,
          approval: BatchApproval | None, create: bool) -> CallLedger:
    stamp = code_stamp()
    if digest(list(requests.items())) != B04_SCOPE:
        raise DataError("INVALID_BATCH_SCOPE")
    if stamp["code_digest"] != manifest["code_sha256"]:
        raise DataError("SOURCE_CHANGED")
    if approval is not None:
        if type(approval) is not BatchApproval or stamp["commit"] != BASE:
            raise DataError("INVALID_BATCH_AUTHORITY")
        approval.check()
    elif stamp["commit"] != BASE and subprocess.run(
            ["git", "merge-base", "--is-ancestor", BASE, stamp["commit"]], cwd=PROJECT,
            env={"GIT_NO_LAZY_FETCH": "1", "GIT_NO_REPLACE_OBJECTS": "1"}).returncode:
        raise DataError("B04_BASE_MISMATCH")
    if create:
        if approval is None:
            raise DataError("ONLINE_NOT_AUTHORIZED")
        _initialize(folder, manifest, plans, stamp)
    run = read_json(folder / "manifest.json")
    if (digest(run["plan"]) != digest(manifest) or run["stamp"]["commit"] != BASE
            or read_json(folder.with_suffix(".started")) != {"run_sha256": digest(run)}):
        raise DataError("BATCH_CHANGED")
    for p in plans:
        path = folder / p.protocol
        if outside_repo(path) != path or digest(read_json(path / "manifest.json")) != digest(p.manifest):
            raise DataError("PLAN_CHANGED")
    for name, content in source_files(manifest).items():
        path = folder / "source" / name
        if path.resolve() != path or path.read_bytes() != content:
            raise DataError("SOURCE_CHANGED")
    return CallLedger(folder, b04_config(), digest(run), approval=approval, create=create,
                      requests=requests, started=run["started"])


def _history(ledger: CallLedger) -> dict[str, list]:
    jobs = {digest(key): key for key in ledger.requests}
    history = {k: [] for k in jobs.values()}
    for e in ledger.events():
        key = jobs.get(e["sample"])
        if (key is None or e["fingerprint"] != ledger.requests[key]
                or e["state"] not in ("reserved", "pending", "success", "retry", "failed")
                or e["attempt"] != len(history[key])+1 or e["attempt"] > 2
                or history[key] and history[key][-1]["state"] != "retry"
                or e["state"] == "retry" and (e["tokens"] or e["attempt"] != 1)
                or e["state"] == "success" and not e["dispatched"]):
            raise DataError("INVALID_CALL_CHECKPOINT")
        history[key].append(e)
    return history


def _blocked(events: list) -> str | None:
    for e in events:
        if e["reason"] in BLOCKING:
            return e["reason"]
        if e["state"] in ("reserved", "pending"):
            return "RECONCILIATION_REQUIRED"
    return None


async def dispatch(ledger: CallLedger, plans: list[Plan]) -> str | None:
    history = _history(ledger)
    blocked = _blocked([e for group in history.values() for e in group])
    if blocked:
        return blocked

    def pending(key: str) -> bool:
        return not history[key] or history[key][-1]["state"] == "retry"

    if not any(pending(key) for key in history):
        return None
    if ledger.remaining() <= 0:
        return "DEADLINE_EXCEEDED"
    stop = asyncio.Event()
    reasons = []
    async with ledger, chat_session(ledger.config, ledger=ledger, stop=stop) as send:
        async def worker(queue) -> None:
            while not stop.is_set():
                job = next(queue, None)
                if job is None:
                    return
                try:
                    adapter = QwenAdapter(ledger, job.key, job.scope, live=send)
                    await adapter.agenerate(job.packed.request, checkpoint=True, stop=stop)
                except DataError as exc:
                    # A settled bad response counts as a failure, never a new generation.
                    previous = await asyncio.to_thread(ledger.events)
                    last = next((e for e in reversed(previous) if e["sample"] == digest(job.key)), None)
                    if not last or last["state"] != "failed" or stop.is_set():
                        reasons.append(exc.code)
                        stop.set()

        for plan in plans:
            queue = iter(job for job in plan.jobs if pending(job.key))
            async with asyncio.TaskGroup() as group:
                for _ in range(ledger.config.llm.concurrency):
                    group.create_task(worker(queue))
            history = _history(ledger)
            blocked = _blocked([e for group in history.values() for e in group])
            if blocked or stop.is_set() or any(pending(job.key) for job in plan.jobs):
                return blocked or next(iter(reasons), "INCOMPLETE_RUN")
    return None


def _predictions(plan: Plan, history: dict) -> list:
    rows = []
    for job, item in zip(plan.jobs, plan.manifest["items"], strict=True):
        attempts = history[job.key]
        event = attempts[-1] if attempts else {}
        result = event.get("result") or {}
        refs = result.get("citations")
        good = list(dict.fromkeys(result.get("valid_refs", refs or [])))
        if (result and result.get("mode") != "online"
                or any(s not in job.packed.mapping for s in good)
                or event.get("state") == "success" and (not result.get("answer") or refs is None)):
            raise DataError("INVALID_CALL_CHECKPOINT")
        rows.append({"sample_id": item["sample_id"], "sample": digest(job.key),
                     "state": event.get("state", "not_started"),
                     "sent": any(e["dispatched"] for e in attempts),
                     "error": None if event.get("state") == "success" else event.get("reason", "UNSENT"),
                     "mode": "online", "answer": result.get("answer"), "citations": refs,
                     "valid_refs": good, "invalid_count": result.get("invalid_count", 0),
                     "settled_ns": event.get("settled_ns"), "attempts": len(attempts),
                     "mapping": job.packed.mapping, "packing": job.packed.stats})
    return rows


def _results(ledger: CallLedger, plans: list[Plan]) -> tuple[dict, bool]:
    history = _history(ledger)
    results = {}
    complete = True
    start = int(ledger.started*1e9)
    for plan in plans:
        rows = _predictions(plan, history)
        events = sorted([e for j in plan.jobs for e in history[j.key]], key=lambda e: e["number"])
        done = all(r["state"] in TERMINAL and r["sent"] for r in rows)
        metrics = efficiency(rows, events, start)
        metrics["complete"] = done
        complete &= done
        results[plan.protocol] = {"predictions.jsonl": rows, "events.jsonl": events,
                                  "failures.jsonl": [e for e in events if e["state"] != "success"],
                                  "efficiency.json": metrics}
        if done:
            start = max(e["settled_ns"] for e in events)
    return results, complete


def _outputs(folder: Path, ledger: CallLedger, plans: list[Plan], *, write: bool) -> tuple[dict, bool]:
    results, complete = _results(ledger, plans)
    receipt = ledger.completion()
    expected = {"results": digest(results), "identity": ledger.identity}
    if receipt is not None and (not complete or receipt != expected):
        raise DataError("INVALID_COMPLETION")
    if complete and write and receipt is None:
        ledger.seal_completion(expected, len(ledger.events()))
        receipt = expected
    if complete and receipt is None:
        raise DataError("MISSING_SEAL")
    for name, files in results.items():
        target = folder / name / "output"
        if write or target.exists():
            if files["efficiency.json"]["complete"]:
                _verify(target, files, create=write)
            elif target.exists():
                raise DataError("UNSEALED_OUTPUT")
        elif files["efficiency.json"]["complete"]:
            raise DataError("MISSING_OUTPUT")
    return results, complete


def _evaluate(folder: Path, plans: list[Plan], results: dict, complete: bool, replay: bool) -> dict:
    reports = {}
    for plan in plans:
        name = plan.protocol
        files = results[name]
        report_files = score(plan, files["predictions.jsonl"])
        reports[name] = report_files
    comparisons = pair(*(reports[p]["cases.jsonl"] for p in PROTOCOLS))
    destination = folder / ("evaluation" if complete else "partial-" + digest(results))
    # Publish the two scores and their comparison as one directory.
    values = {f"{p}/{name}": v for p, group in reports.items() for name, v in group.items()}
    values["paired.json"] = comparisons
    values["seal.json"] = {"inputs": digest(results), "scores": digest(values)}
    if not replay and not destination.exists():
        publish(destination, values)
    if not destination.is_dir() or destination.is_symlink():
        raise DataError("MISSING_EVALUATION")
    if {p.name for p in destination.iterdir()} != {*PROTOCOLS, "paired.json", "seal.json"}:
        raise DataError("EVALUATION_MISMATCH")
    for p, group in reports.items():
        _verify(destination / p, group)
    for file in ("paired.json", "seal.json"):
        if digest(read_json(destination / file)) != digest(values[file]):
            raise DataError("REPLAY_MISMATCH")
    return {"official": {p: reports[p]["metrics.json"]["official"] for p in PROTOCOLS},
            "paired": comparisons["counts"], "seal": values["seal.json"]}


def run(action: str, approval: BatchApproval | None = None, plan_digest: str | None = None) -> dict:
    live = action in ("online", "resume")
    if live:
        if type(approval) is not BatchApproval:
            raise DataError("ONLINE_NOT_AUTHORIZED")
        approval.check()
    elif approval is not None or action not in ("dry-run", "status", "score", "replay"):
        raise DataError("INVALID_ACTION")
    manifest, plans, requests = preflight()
    summary = report(manifest, plans)
    if action == "dry-run":
        return summary
    if summary["over"] or live and summary["plan"] != plan_digest:
        raise DataError("PREFLIGHT_FAILED")
    folder = path_for(B03_ROOT, B04_RUN)
    with exclusive(folder.parent):
        ledger = _open(folder, manifest, plans, requests, approval, action == "online")
        before = ledger.events()
        if live:
            if ledger.completion() is not None:
                # The receipt and all events must match before completing an interrupted rename.
                _outputs(folder, ledger, plans, write=True)
            for plan in plans:
                if (folder / plan.protocol / "output").exists():
                    prior, _ = _results(ledger, plans)
                    _verify(folder / plan.protocol / "output", prior[plan.protocol])
        stop = asyncio.run(dispatch(ledger, plans)) if live else None
        results, complete = _outputs(folder, ledger, plans, write=live)
        events = ledger.events()
        output = {"action": action, "complete": complete, "stop": stop or _blocked(events),
                  "new_dispatches": sum(e["dispatched"] for e in events[len(before):]),
                  "protocols": {k: v["efficiency.json"] for k, v in results.items()}}
        if action in ("score", "replay"):
            output.update(_evaluate(folder, plans, results, complete, action == "replay"))
        return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("dry-run", "online", "resume", "status", "score", "replay"))
    parser.add_argument("--plan")
    parser.add_argument("--confirmed-free-tokens", type=int)
    parser.add_argument("--stop-enabled", action="store_true")
    parser.add_argument("--usage-and-data-authorized", action="store_true")
    parser.add_argument("--credential-confirmed", action="store_true")
    args = parser.parse_args()
    approval = None
    if args.action in ("online", "resume"):
        approval = BatchApproval(args.confirmed_free_tokens, args.stop_enabled,
                                 args.usage_and_data_authorized, args.credential_confirmed)
    os.umask(0o077)
    try:
        result = run(args.action, approval, args.plan)
    except DataError as exc:
        print(json.dumps({"error": exc.code}))
        return 1
    except Exception:
        print('{"error":"BATCH_EXECUTION_ERROR"}')
        return 1
    print(json.dumps(result, sort_keys=True))
    return int(bool(result.get("over")) or result.get("complete") is False)


if __name__ == "__main__":
    raise SystemExit(main())
