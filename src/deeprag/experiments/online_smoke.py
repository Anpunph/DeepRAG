"""B03 only. No caller-supplied questions, run directories, endpoints or alternate samples."""

import argparse
import asyncio
import json
import math
import subprocess
from time import perf_counter_ns

from deeprag.config import B03_ROOT, B03_RUN, B03_SAMPLE, TrialApproval, b03_config
from deeprag.data.build import frozen_path
from deeprag.data.contracts import DataError, digest, outside_repo, write_json
from deeprag.data.corpus import APPROVED_MANIFEST, Corpus, Item, build_scope
from deeprag.data.models import Document
from deeprag.evaluation import hotpot
from deeprag.generation.budget import UNITS, CallLedger, upper_bound
from deeprag.generation.offline import ONLINE_VERSION, PACKING, Packed, QuestionInput, pack
from deeprag.generation.qwen import QwenAdapter, input_bound, trial_request
from deeprag.generation.transport import chat_session
from deeprag.retrieval.bm25 import CONFIG, BM25Index

from .benchmark import PROJECT, code_stamp
from .ledger import TERMINAL, exclusive, publish, read_json
from .retrieval import _encode
from .smoke import VIEW, path_for

BASE = "11423ac6b60dac516cf28a5bc02e13c0845e09d5"
REPLAY_POLICY = PROJECT / "policies/b03-replay-v1.json"
# Full A09 approved frozen file manifest and first Distractor top ten (including scores).
FROZEN = "c09803b10d9ee1c0a73227fa0de455f184d9ab11f24be97c5bc4502480ad08db"
RANKING = "7806e3cd98758a406d26cc494c6cdfb98ffe9293fbeedfe6621293468600a596"


def _smoke_file(name: str) -> list:
    folder = frozen_path(B03_ROOT, 42)
    if outside_repo(folder) != folder or name not in (
            VIEW, "visible/Smoke/questions.json", "visible/Smoke/documents.json"):
        raise DataError("INVALID_SCOPE")
    manifest = read_json(folder / "manifest.json")
    if digest(manifest) != FROZEN or digest(manifest["manifest"]) != APPROVED_MANIFEST:
        raise DataError("FROZEN_MANIFEST_MISMATCH")
    smoke, = (p for p in manifest["assignment"]["partitions"] if p["name"] == "Smoke")
    if smoke["groups"][0]["sample_ids"][0] != B03_SAMPLE:
        raise DataError("INVALID_MEMBERSHIP")
    path = folder / name
    if outside_repo(path) != path:
        raise DataError("INVALID_SCOPE")
    rows = read_json(path)
    if digest(rows) != manifest["files"][name]:
        raise DataError("FROZEN_FILE_MISMATCH")
    if name != "visible/Smoke/documents.json" and rows[0]["sample_id"] != B03_SAMPLE:
        raise DataError("INVALID_MEMBERSHIP")
    return rows


def _first() -> tuple[QuestionInput, Corpus]:
    """Trusted candidate join. Project only the approved question and its paragraphs."""
    question = QuestionInput(**_smoke_file("visible/Smoke/questions.json")[0])
    ids = _smoke_file(VIEW)[0]["document_ids"]
    docs = {d["document_id"]: d for d in _smoke_file("visible/Smoke/documents.json")}
    paragraphs = tuple(Document(docs[k]["document_title"],
                                tuple(s["text"] for s in docs[k]["sentences"])) for k in ids)
    item = Item("Smoke", question.sample_id, question.question, paragraphs, {})
    return question, build_scope("Smoke", "Distractor", [item])


def _run_code(action: str, saved: dict | None, stamp: dict) -> str:
    """Return the producer digest for the original ledger, never an online waiver."""
    if stamp["commit"] != BASE:
        if action == "online" or subprocess.run(
                ["git", "merge-base", "--is-ancestor", BASE, stamp["commit"]],
                cwd=PROJECT, env={"GIT_NO_LAZY_FETCH": "1", "GIT_NO_REPLACE_OBJECTS": "1"},
                stderr=subprocess.DEVNULL).returncode:
            raise DataError("B03_BASE_MISMATCH")
    current = stamp["code_digest"]
    if saved is None:
        return current
    if not isinstance(saved, dict) or saved.get("base") != BASE:
        raise DataError("B03_RUN_MISMATCH")
    recorded = saved.get("code_sha256")
    if recorded != current:
        # Only this reviewed producer/reader pair may differ. The existing manifest,
        # ledger, and output seals still bind the exact original producer.
        if action not in ("check", "replay") or read_json(REPLAY_POLICY) != {
                "base": BASE, "producer_sha256": recorded, "reader_sha256": current}:
            raise DataError("B03_CODE_MISMATCH")
    return recorded


def _prepare(saved: dict | None, action: str) -> tuple[dict, Corpus, Packed]:
    config = b03_config()
    stamp = code_stamp()
    producer = _run_code(action, saved, stamp)
    question, corpus = _first()
    start = perf_counter_ns()
    if saved is None:
        index = BM25Index(corpus.version, tuple(corpus.chunks.values()))
        ranking = [[h.chunk_id, h.score] for h in index.search(question.question, PACKING["top_k"])]
        retrieval_ns = perf_counter_ns() - start
        version = index.version
    else:
        ranking, retrieval_ns = saved.get("ranking"), saved.get("retrieval_ns")
        version = digest({"corpus": corpus.version, "config": CONFIG, "chunks": corpus.public()["chunks"]})
    if (digest([question.sample_id, corpus.version, version, ranking]) != RANKING
            or type(retrieval_ns) is not int or retrieval_ns < 0):
        raise DataError("B03_RANKING_MISMATCH")
    packed = pack(question, [corpus.chunks[cid] for cid, _ in ranking])
    body = trial_request(packed.request, config)
    hotpot.script_bytes(B03_ROOT / "upstream/hotpot")
    manifest = {
        "run_id": B03_RUN, "base": BASE, "code_sha256": producer,
        "lock_sha256": stamp["files"]["uv.lock"], "adapter": ONLINE_VERSION,
        "sample_id": question.sample_id, "protocol": "Distractor", "strategy": "E1",
        "frozen_sha256": FROZEN, "corpus": corpus.version, "index": version,
        "ranking": ranking, "retrieval_ns": retrieval_ns, "packing": packed.stats,
        "map_sha256": digest(packed.mapping), "request_sha256": digest(body),
        "input_upper_bound": input_bound(body), "reservation_tokens": upper_bound(config.llm)[0],
        "trial_only": True, "paid_cap_cny": 0, **config.snapshot(),
    }
    if saved is not None and digest(manifest) != digest(saved):
        raise DataError("B03_RUN_MISMATCH")
    return manifest, corpus, packed


async def _dispatch(ledger: CallLedger, manifest: dict, packed: Packed) -> None:
    async with ledger, chat_session(ledger.config, ledger=ledger) as send:
        adapter = QwenAdapter(ledger, B03_SAMPLE, digest(manifest), live=send)
        await adapter.agenerate(packed.request, checkpoint=True)


def _score(corpus: Corpus, packed: Packed, event: dict) -> dict:
    """Join labels only for trusted local scoring. Never publish raw question IDs."""
    pred = event["result"] or {"answer": None, "citations": None, "mode": "online"}
    if pred.get("mode") != "online":
        raise DataError("INVALID_TRIAL_RESULT")
    ref = _smoke_file(VIEW)[0]
    official, gold, citations = hotpot.export(
        [ref], [{"sample_id": B03_SAMPLE, **pred}], {B03_SAMPLE: packed.mapping},
        {B03_SAMPLE: corpus.chunks})
    report = hotpot.execute(B03_ROOT / "upstream/hotpot", official, gold)
    diagnostic = hotpot.diagnose(official, gold)
    if report["error"] or any(not math.isclose(report["metrics"][k], v, rel_tol=0,
                                                abs_tol=hotpot.TOLERANCE)
                              for k, v in diagnostic["macro"].items()):
        raise DataError(report["error"] or "SCORER_MISMATCH")
    support = set(map(tuple, gold[0]["supporting_facts"]))
    visible = {(r["title"], r["sent_id"]) for r in packed.mapping.values()}
    cited = set(map(tuple, official["sp"].get(ref["original_id"], [])))
    valid = event["state"] == "success" and citations[0]["sp_exported"] and citations[0]["answer_exported"]
    outcome = ("abstention" if valid and pred["answer"].strip().casefold() == "noanswer"
               else "answer" if valid else event["reason"])
    audit = {k: report[k] for k in ("metrics", "upstream", "prediction_digest",
                                    "gold_digest", "returncode")}
    audit["stdout"] = report["stdout"].replace(ref["original_id"], "[redacted]")
    audit["warnings"] = len(report["warnings"])
    return {
        "prediction.json": {**pred, "outcome": outcome, "valid": valid},
        "official.json": audit,
        "diagnostics.json": {"independent": diagnostic, "citations": citations[0],
                             "evidence": [packed.mapping[k] for k in pred["citations"] or []],
                             "visible_gold": len(visible & support), "required": len(support),
                             "cited_gold": len(cited & support), "distinct_citations": len(cited)},
    }


def _account(events: list[dict]) -> dict:
    known = [json.loads(e["usage"]) for e in events if e["usage"] is not None]
    amounts = sum(e["amount"] for e in events if e["state"] in TERMINAL)
    return {"attempts": len(events), "dispatches": sum(e["dispatched"] for e in events),
            "http_status": events[-1]["http"],
            "state": events[-1]["state"], "reason": events[-1]["reason"],
            "known_input": sum(u["ordinary"] + u["cached"] for u in known),
            "known_output": sum(u["completion"] for u in known),
            "known_tokens": sum(u["ordinary"] + u["cached"] + u["completion"] for u in known),
            "nominal_cny": amounts / UNITS, "paid_cap_cny": 0, "actual_bill_cny": None,
            "held_tokens": sum(e["tokens"] for e in events if e["state"] in ("reserved", "pending")),
            "held_cny": (sum(e["amount"] for e in events) - amounts) / UNITS,
            "generation_ns": sum((e["elapsed_ns"] or 0) + (e["wait_ns"] or 0) for e in events)}


def _run(action: str, approval: TrialApproval | None) -> dict:
    start = perf_counter_ns()
    folder = path_for(B03_ROOT, B03_RUN)
    create = not folder.exists()
    if action == "online":
        if type(approval) is not TrialApproval:
            raise DataError("ONLINE_NOT_AUTHORIZED")
        approval.check()
    elif action not in ("check", "replay") or approval is not None:
        raise DataError("INVALID_ACTION")
    if create and action == "replay":
        raise DataError("MISSING_CALL_LEDGER")
    saved = None if create else read_json(folder / "manifest.json")
    if not create and not isinstance(saved, dict):
        raise DataError("B03_RUN_MISMATCH")
    manifest, corpus, packed = _prepare(saved, action)
    summary = {"question": packed.request.question, "input_upper_bound": manifest["input_upper_bound"],
               "context_codepoints": packed.stats["used"], "visible": len(packed.mapping),
               "retrieval_ms": manifest["retrieval_ns"] / 1e6, "action": action}
    if action == "check":
        return summary
    if create:
        folder.mkdir(mode=0o700)
        write_json(folder / "manifest.json", manifest)
    ledger = CallLedger(folder, b03_config(), digest(manifest), create=create, approval=approval)
    events = ledger.events()
    prior_dispatches = sum(e["dispatched"] for e in events)
    receipt = ledger.completion()
    target = folder / "output"
    if target.is_symlink() or target.exists() and receipt is None:
        raise DataError("UNSEALED_OUTPUT")
    if action == "replay" and (receipt is None or not target.is_dir()):
        raise DataError("INCOMPLETE_RUN")
    if not events or events[-1]["state"] == "retry":
        if action != "online" or receipt is not None:
            raise DataError("INCOMPLETE_RUN")
        try:
            asyncio.run(_dispatch(ledger, manifest, packed))
        except DataError:
            current = ledger.events()
            if len(current) == len(events) or current[-1]["state"] == "retry":
                raise
        events = ledger.events()
    if not events or any(e["sample"] != digest(B03_SAMPLE) for e in events):
        raise DataError("INVALID_CALL_CHECKPOINT")
    account = _account(events)
    summary.update(account, new_dispatches=account["dispatches"] - prior_dispatches)
    if account["state"] not in TERMINAL:
        if receipt is not None:
            raise DataError("INVALID_COMPLETION")
        return {**summary, "status": "RECONCILIATION_REQUIRED"}
    files = _score(corpus, packed, events[-1])
    files["account.json"] = account
    files["events.jsonl"] = events
    if receipt is None:
        elapsed = perf_counter_ns() - start if create else None
        receipt = {"output_sha256": digest([ledger.identity, files, elapsed]), "end_to_end_ns": elapsed}
        ledger.seal_completion(receipt, len(events))
    if (receipt.keys() != {"output_sha256", "end_to_end_ns"}
            or receipt["output_sha256"] != digest([ledger.identity, files, receipt["end_to_end_ns"]])):
        raise DataError("INVALID_COMPLETION")
    if action == "online" and not target.exists():
        publish(target, files)
    if (not target.is_dir() or {p.name for p in target.iterdir()} != files.keys()
            or any((target / k).is_symlink() or not (target / k).is_file()
                   or (target / k).read_bytes() != _encode(k, v) for k, v in files.items())):
        raise DataError("OUTPUT_MISMATCH")
    return {**summary, "prediction": files["prediction.json"], "official": files["official.json"]["metrics"],
            "status": "VALID_RESPONSE" if files["prediction.json"]["valid"] else "INVALID_RESPONSE",
            "end_to_end_ns": receipt["end_to_end_ns"], "verified": True}


def run(action: str = "check", approval: TrialApproval | None = None) -> dict:
    """Single fixed authorization directory. Serialize creation as well as resumption."""
    with exclusive(B03_ROOT / "runs"):
        return _run(action, approval)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "online", "replay"), nargs="?", default="check")
    parser.add_argument("--confirmed-free-tokens", type=int)
    parser.add_argument("--stop-enabled", action="store_true")
    parser.add_argument("--usage-and-data-authorized", action="store_true")
    parser.add_argument("--credential-confirmed", action="store_true")
    args = parser.parse_args()
    approval = None
    if args.action == "online":
        approval = TrialApproval(args.confirmed_free_tokens, args.stop_enabled,
                                 args.usage_and_data_authorized, args.credential_confirmed)
    try:
        report = run(args.action, approval)
    except DataError as exc:
        parser.exit(1, exc.code + "\n")
    except Exception:
        parser.exit(1, "B03_EXECUTION_ERROR\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
