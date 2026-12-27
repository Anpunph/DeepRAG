"""Trusted B05 join. No transport, generation, or search in the scoring path."""
import json
import math
from collections import Counter
from statistics import fmean

from deeprag.config import B03_ROOT
from deeprag.data.contracts import DataError, digest
from deeprag.evaluation import hotpot
from deeprag.generation.budget import UNITS

from .batch_plan import Plan
from .benchmark import distribution
from .ledger import TERMINAL
from .online_smoke import _smoke_file
from .scoring import _labels, _retention, _retrieval
from .smoke import VIEW


def _ratio(a: int, b: int) -> float | None:
    return a / b if b else None


def efficiency(rows: list, events: list, start_ns: int) -> dict:
    sent = [e for e in events if e["dispatched"]]
    measured = [e for e in sent if e["http_end_ns"]]
    edges = sorted((e[name], delta) for e in measured
                   for name, delta in (("http_start_ns", 1), ("http_end_ns", -1)))
    active = peak = 0
    for _, delta in edges:
        active += delta
        peak = max(peak, active)
    end = max((e["settled_ns"] or e["sent_ns"] or start_ns for e in events), default=start_ns)
    seconds = (end - start_ns) / 1e9
    latencies = [(r["settled_ns"] - start_ns) / 1e6 for r in rows if r["settled_ns"] and r["sent"]]
    good = sum(r["state"] == "success" for r in rows)
    failed = sum(r["sent"] and r["state"] != "success" for r in rows)
    usage = [json.loads(e["usage"]) for e in sent if e["usage"]]
    inputs = sum(u["ordinary"] + u["cached"] for u in usage)
    outputs = sum(u["completion"] for u in usage)
    settled = [e for e in events if e["state"] not in ("reserved", "pending")]
    per_question = [sum(e["tokens"] for e in sent if e["sample"] == r["sample"])
                    for r in rows if r["sent"] and r["state"] in TERMINAL]
    return {
        "planned": len(rows), "success": good, "failed": failed, "unsent": len(rows)-good-failed,
        "requests": len(sent), "retries": sum(e["attempt"] > 1 for e in sent),
        "attempt_failure_rate": _ratio(len(sent)-good, len(sent)), "failure_rate": failed / len(rows),
        "http_429": sum(e["http"] == 429 for e in sent),
        "wait_seconds": sum(e["wait_ns"] or 0 for e in events) / 1e9,
        "input": inputs, "cached": sum(u["cached"] for u in usage), "output": outputs,
        "tokens": inputs + outputs, "mean_tokens": fmean(per_question) if per_question else None,
        "known_questions": len(per_question), "unknown_usage": len(sent)-len(usage),
        "held_tokens": sum(e["tokens"] for e in events if e not in settled),
        "reserved_tokens": len(events)*2570, "nominal_cny": sum(e["amount"] for e in settled) / UNITS,
        "paid_cap_cny": 0, "actual_bill_cny": None, "actual_free_debit": None,
        "http_ms": distribution([(e["http_end_ns"]-e["http_start_ns"])/1e6 for e in measured]),
        "question_ms": distribution(latencies), "peak": peak, "seconds": seconds,
        "success_per_second": good / seconds if seconds > 0 else None,
    }


def _case(pred: dict, score: dict, hit: dict, retention: dict, job, row: dict) -> dict:
    gold = set(map(tuple, row["gold"]["supporting_facts"]))
    mapping = job.packed.mapping
    valid = pred["valid_refs"]
    pairs = {(mapping[s]["title"], mapping[s]["sent_id"]) for s in valid}
    matched = len(pairs & gold)
    invalid = pred["invalid_count"]
    answer = pred["answer"]
    exact = bool(score["em"])
    refused = bool(answer and answer.strip().casefold() == "noanswer")
    technical = pred["state"] != "success"
    outcome = ("abstention" if refused else "technical" if not answer else "exact" if exact
               else "partial" if score["f1"] else "wrong")
    top = hit["at"]["10"]
    layer = "missing" if not top["complete"] else "retained" if retention["complete"] else "lost"
    flags = []
    if layer != "retained":
        flags.append("retrieval" if layer == "missing" else "packing")
    if technical:
        flags.append("technical")
    if not exact:
        flags.append(outcome if outcome != "wrong" else "answer_mismatch")
    if invalid:
        flags.append("invalid_citation")
    if not (pairs or invalid):
        flags.append("no_citation")
    if pairs - gold:
        flags.append("off_gold")
    if gold - pairs:
        flags.append("incomplete_citation")
    # Attribute the earliest observable gap on non-exact Joint, never infer causation.
    primary = ("joint_exact" if score["joint_em"] else "retrieval" if layer == "missing"
               else "packing" if layer == "lost" else "technical" if technical
               else "abstention" if refused else "answer_mismatch" if not exact else "citation")
    return {
        "sample_id": pred["sample_id"], "scores": score, "outcome": outcome,
        "technical": technical, "error": pred["error"], "layer": layer, "retention": retention,
        "primary": primary, "signals": sorted(set(flags)), "gold": len(gold),
        "valid": len(pairs), "invalid": invalid, "matched": matched,
        "coverage": matched / len(gold), "codepoints": job.packed.stats["used"],
        "retrieved_complete": top["complete"], "mrr": hit["chunk_mrr"],
        "sentence_recall": top["sentence"], "miss_signals": hit["signals"],
        "semantic_review": "unreviewed",
    }


def summarize(cases: list) -> dict:
    valid, invalid, matched = (sum(c[k] for c in cases) for k in ("valid", "invalid", "matched"))
    layers = {}
    for name in ("retained", "lost", "missing"):
        group = [c["scores"] for c in cases if c["layer"] == name]
        layers[name] = {"n": len(group), **{
            f: fmean(g[f] for g in group) if group else None for f in ("f1", "joint_f1")}}
    return {
        "layers": layers, "answers": dict(Counter(c["outcome"] for c in cases)),
        "primary": dict(Counter(c["primary"] for c in cases)),
        "signals": dict(Counter(f for c in cases for f in c["signals"])),
        "citations": {"valid": valid, "invalid": invalid, "matched": matched,
                      "legal_rate": _ratio(valid, valid+invalid),
                      "invalid_rate": _ratio(invalid, valid+invalid),
                      "accuracy": _ratio(matched, valid+invalid),
                      "coverage": fmean(c["coverage"] for c in cases),
                      "none": sum(not (c["valid"] or c["invalid"]) for c in cases)},
        "budget_fraction": fmean(c["codepoints"] for c in cases) / 1200,
    }


def score(plan: Plan, predictions: list) -> dict:
    refs = _smoke_file(VIEW)
    keys = [r["sample_id"] for r in refs]
    if (len(keys) != 20 or keys != [r["sample_id"] for r in predictions]
            or keys != [r["sample_id"] for r in plan.rankings]):
        raise DataError("SCORE_MEMBERSHIP")
    labels = _labels(plan.bundle, refs, _smoke_file("visible/Smoke/documents.json"))
    retrieval = _retrieval(plan.bundle, plan.rankings, refs, plan.chunks, labels)
    maps = {k: j.packed.mapping for k, j in zip(keys, plan.jobs, strict=True)}
    packs = [{"sample_id": k, "packing": j.packed.stats, "mapping": maps[k]}
             for k, j in zip(keys, plan.jobs, strict=True)]
    retention = _retention(packs, plan.bundle, plan.chunks, labels)
    catalogs = {k: plan.chunks[plan.bundle["queries"][k]["scope"]] for k in keys}
    official, gold, citations = hotpot.export(refs, predictions, maps, catalogs)
    raw = hotpot.execute(B03_ROOT / "upstream/hotpot", official, gold)
    diagnostic = hotpot.diagnose(official, gold)
    if raw["error"] or any(not math.isclose(raw["metrics"][f], diagnostic["macro"][f],
                                             abs_tol=hotpot.TOLERANCE, rel_tol=0)
                           for f in hotpot.FIELDS):
        raise DataError(raw["error"] or "SCORER_MISMATCH")
    for ref in refs:
        for key in ("stdout", "stderr"):
            raw[key] = raw[key].replace(ref["original_id"], "[redacted]")
    raw["warnings"] = [line for line in raw["stdout"].splitlines() if line.startswith("missing ")]
    cases = [_case(*parts) for parts in zip(predictions, diagnostic["rows"], retrieval["per_query.jsonl"],
                                           retention.pop("rows"), plan.jobs, refs, strict=True)]
    metrics = {"n": 20, "official": raw["metrics"], "retrieval": retrieval["metrics.json"],
               "packing": retention, **summarize(cases)}
    return {"metrics.json": metrics, "official.json": raw, "diagnostic.json": diagnostic,
            "cases.jsonl": cases, "citations.jsonl": citations, "retrieval.jsonl": retrieval["per_query.jsonl"]}


def pair(left: list, right: list) -> dict:
    keys = [r["sample_id"] for r in left]
    if len(keys) != 20 or len(set(keys)) != 20 or keys != [r["sample_id"] for r in right]:
        raise DataError("PAIR_MEMBERSHIP")
    rows = []
    for a, b in zip(left, right, strict=True):
        tag = ("correct" if a["scores"]["em"] else "miss") + "/" + (
            "correct" if b["scores"]["em"] else "miss")
        rows.append({"sample_id": a["sample_id"], "pair": tag, "distractor": a, "pooled": b})
    counts = Counter(x["pair"] for x in rows)
    return {"n": 20, "counts": {k: counts[k] for k in
            ("correct/correct", "correct/miss", "miss/correct", "miss/miss")},
            "transitions": dict(Counter(a["layer"] + "/" + b["layer"]
                                        for a, b in zip(left, right, strict=True))),
            "records_sha256": digest(rows), "rows": rows}
