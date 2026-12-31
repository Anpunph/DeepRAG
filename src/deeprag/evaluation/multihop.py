"""P3-07. Offline, fixed-denominator evaluation of a single protocol and comparison."""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING

from deeprag.data.contracts import DataError
from deeprag.generation.budget import UNITS
from deeprag.retrieval.chunks import Chunk

from . import hotpot
from .evidence import mapped_keys, sentence_map, support_keys
from .paired import _covered, paired_means, ratio

if TYPE_CHECKING:
    from deeprag.multihop.runner import Bundle


def evidence(result, catalog, reference):
    gold = support_keys(reference, sentence_map(catalog.values()))

    def found(ids):
        return gold & _covered(catalog, ids)

    seen, previous, hops = set(), set(), []
    for trace in result.get("traces", []):
        pool = found(k for k, _ in trace["pool"])
        top = found(k for k, _ in trace["reranked"][:10])
        hops.append(dict(added=len(pool - seen), repeated=len(pool & seen),
                         lost_from_previous=len(previous - pool), top10_loss=len(pool - top),
                         cumulative=len(pool | seen)))
        seen.update(pool)
        previous = pool
    order = result.get("ranking", {}).get("order", [])
    top = found(order[:10])
    visible = gold & mapped_keys(result.get("packed", {}).get("mapping", {}), catalog)
    if not visible <= top <= seen:
        raise DataError("EVIDENCE_CONSERVATION")
    rank = None
    covered = set()
    for i, key in enumerate(order, 1):
        covered.update(found([key]))
        if covered == gold:
            rank = i
            break
    metrics = {f"cer{k}": float(rank is not None and rank <= k) for k in (3, 5, 10)}
    metrics.update(packed=float(visible == gold), sentence10=len(top) / len(gold),
                   visible_recall=len(visible) / len(gold))
    return dict(hops=hops, latest_rank=rank, pool_complete=seen == gold,
                packing_loss=len(top - visible), metrics=metrics)


def _reason(row, ev, raw):
    result = row["result"]
    if row["error"]:
        return row["error"]
    if not ev["pool_complete"]:
        if result["plan"] and result["plan"]["error"]:
            return "plan"
        if result["binding"] and result["binding"]["status"] != "found":
            return "bridge"
        return result["stop"] or "retrieval"
    m = ev["metrics"]
    if not m["cer10"]:
        return "ranking"
    if not m["packed"]:
        return "packing"
    if not raw:
        if result["prediction"]["error"]:
            return result["prediction"]["error"]
        if not m["em"]:
            return "answer_mismatch"
        if not m["sp_em"]:
            return "citation_mismatch"
    return "complete"


def _arm(rows, references, scorer, raw):
    from deeprag.multihop.profile import ADAPTIVE

    catalogs, maps, predictions, details = {}, {}, [], []
    for row, ref in zip(rows, references, strict=True):
        key = ref["sample_id"]
        result = row["result"] or {}
        if result and (result["trial"] != row["trial"] or
                       (not raw and result["prediction"]["sample_id"] != key)):
            raise DataError("WRONG_SAMPLE")
        if result and row["trial"]["arm"] in ADAPTIVE:
            limit = {"single": 1, "multi": 2}.get(result.get("route"))
            if (not limit or result["planned"] != limit or not result.get("stop")
                    or not 1 <= len(result["traces"]) == result["completed"] <= limit):
                raise DataError("INVALID_ROUTE")
        catalogs[key] = {k: Chunk.parse(c) for t in result.get("traces", [])
                         for k, c in t["chunks"].items()}
        if result and not raw:
            maps[key] = result["packed"]["mapping"]
            predictions.append(result["prediction"])
        details.append(dict(sample_id=key, **evidence(result, catalogs[key], ref),
                            failure=row["error"], stop=result.get("stop"),
                            route=result.get("route"), route_reason=result.get("route_reason"),
                            first_progress=next((event["reason"] for event in result.get("progress", [])), None),
                            candidates=row["candidates"], logical_pairs=row["logical_pairs"],
                            seconds=row["seconds"], costs=row["costs"],
                            plan_valid=result.get("plan_valid"), completed=result.get("completed", 0),
                            binding=(result.get("binding") or {}).get("status"),
                            fallback=result.get("route_reason") != "SINGLE_TARGET" and any(
                                d["source"] == "original" for d in result.get("decisions", [])
                                if result.get("plan"))))
    original = None
    if not raw:
        exported, gold, citations = hotpot.export(references, predictions, maps, catalogs)
        original = hotpot.execute(scorer, exported, gold)
        check = hotpot.diagnose(exported, gold)
        if original["error"] or original["returncode"] or any(
                abs(original["metrics"][k] - value) > hotpot.TOLERANCE
                for k, value in check["macro"].items()):
            raise DataError("OFFICIAL_MISMATCH")
        for item, metrics, citation in zip(details, check["rows"], citations, strict=True):
            item["metrics"].update(metrics)
            item["citation"] = citation
    for item, row in zip(details, rows, strict=True):
        item["reason"] = _reason(row, item, raw)
    costs = {s: {k: sum(r["costs"][s][k] for r in rows) for k in values}
             for s, values in rows[0]["costs"].items()}
    latency = sorted(r["seconds"] for r in rows)
    skipped = sum(x["route_reason"] == "SINGLE_LOOKUP" for x in details)
    return dict(n=len(rows), official=original, rows=details, costs=costs,
                cache_hits=sum(r["hits"] for r in rows), retries=sum(r["retries"] for r in rows),
                technical_failures=sum(bool(x["failure"]) for x in details),
                logical_pairs=sum(x["logical_pairs"] for x in rows),
                candidates=sum(x["candidates"] for x in rows),
                planning_skipped=skipped,
                plan_valid_rate=ratio(sum(x["plan_valid"] is True for x in details),
                                      len(rows) - skipped
                                      if rows[0]["trial"]["arm"].startswith(("e5", "e6")) else 0),
                bridge_fill_rate=ratio(sum(x["binding"] == "found" and x["plan_valid"] is True
                                           for x in details),
                                      sum((r["result"] or {}).get("plan_valid") is True
                                          and r["result"]["plan"]["kind"] == "bridge" for r in rows)),
                nominal_cny=sum(c["nominal"] for c in costs.values()) / UNITS,
                seconds={str(p): latency[math.ceil(p * len(rows) / 100) - 1] for p in (50, 95)},
                reasons=dict(Counter(x["reason"] for x in details)),
                mean={k: fmean(x["metrics"][k] for x in details) for k in details[0]["metrics"]})


def _compare(arms, left, right):
    a, b = [[x["metrics"] for x in arms[name]["rows"]] for name in (left, right)]
    report = dict(paired=paired_means(a, b))
    rates = {}
    for label, condition, target in [
            ("retrieval_recovery", lambda x: not x["cer10"], lambda y: y["cer10"]),
            ("packing_recovery", lambda x: x["cer10"] and not x["packed"], lambda y: y["packed"]),
            ("degradation", lambda x: x["packed"], lambda y: not y["packed"])]:
        values = [target(y) for x, y in zip(a, b, strict=True) if condition(x)]
        rates[label] = dict(count=sum(values), n=len(values), rate=ratio(sum(values), len(values)))
    report["conditional"] = rates
    ranks = [y["latest_rank"] - x["latest_rank"]
             for x, y in zip(arms[left]["rows"], arms[right]["rows"], strict=True)
             if x["latest_rank"] is not None and y["latest_rank"] is not None]
    report["rank_change"] = dict(n=len(ranks), mean=fmean(ranks) if ranks else None)
    return report


def evaluate(bundle: Bundle, references: list[dict], scorer: Path) -> dict:
    from deeprag.multihop.experiment import schedule
    from deeprag.multihop.profile import ADAPTIVE

    bundle.verify()
    data = bundle.data
    ids = [r["sample_id"] for r in references]
    if not data["samples"] or not ids or ids != data["ids"] or len(set(ids)) != len(ids):
        raise DataError("INCOMPLETE_COHORT")
    first = data["samples"][0]["trial"]["scope"]
    names = schedule(first["split"], first["protocol"], data["comparison"])
    if first["protocol"] == "Mixed" or len(names) < 2:
        raise DataError("HOTPOT_PAIRS_REQUIRED")
    groups = {name: {} for name in names}
    subjects = {}
    for sample in data["samples"]:
        trial = sample["trial"]
        arm, sid, scope = trial["arm"], trial["item"]["sample_id"], trial["scope"]
        subject = {k: v for k, v in trial.items() if k != "arm"}
        if (arm not in groups or sid not in ids or sid in groups[arm]
                or subjects.setdefault(sid, subject) != subject
                or any(scope[k] != first[k] for k in ("protocol", "split"))):
            raise DataError("UNPAIRED_RUN")
        groups[arm][sid] = sample
    if any(len(group) != len(ids) for group in groups.values()):
        raise DataError("INCOMPLETE_COHORT")
    arms = {name: _arm([group[k] for k in ids], references, scorer, name == "e5_raw")
            for name, group in groups.items()}
    report = dict(run=data["run"], mode=data["mode"], protocol=first["protocol"],
                  split=first["split"], arms=arms, **_compare(arms, *names[:2]))
    if len(names) == 3 and names[-1] in ADAPTIVE:
        report["e6_minus_e4"] = _compare(arms, names[0], names[2])
        report["e6_minus_e5"] = _compare(arms, names[1], names[2])
    if "e5_raw" in arms:
        for sid, sample in groups["e5_raw"].items():
            raw_result = sample["result"]
            parent = groups["e5_natural"][sid]["result"]
            if raw_result and (raw_result["prediction"] is not None or
                               parent and raw_result["plan"] != parent["plan"]):
                raise DataError("ABLATION_DRIFT")
        b = [x["metrics"] for x in arms["e5_natural"]["rows"]]
        raw = [x["metrics"] for x in arms["e5_raw"]["rows"]]
        report["raw_minus_e5"] = paired_means([{k: x[k] for k in raw[0]} for x in b], raw)
    return report
