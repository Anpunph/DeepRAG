"""P3-07. Offline, fixed-denominator evaluation of a single protocol and comparison."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING

from deeprag.data.contracts import DataError, digest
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
        if result.get("status") in ("refused", "no_answer"):
            return result["status"]
        if result["prediction"]["error"]:
            return result["prediction"]["error"]
        if not m["em"]:
            return "answer_mismatch"
        if not m["sp_em"]:
            return "citation_mismatch"
    return "complete"


def _paired_result(row, profile, catalog):
    """Recompute the delivered evidence from sealed traces. No index or inference."""
    from deeprag.generation.offline import QuestionInput
    from deeprag.generation.verification import resolve_citations
    from deeprag.multihop import HopTrace, Scope, Trial
    from deeprag.multihop.profile import E7
    from deeprag.multihop.runner import delivery, prediction as parse_prediction
    from deeprag.query import fingerprint

    raw = row["trial"]
    trial = Trial(**dict(raw, item=QuestionInput(**raw["item"]), scope=Scope(**raw["scope"])))
    result = row["result"]
    if bool(row["error"]) != (result is None):
        raise DataError("UNPAIRED_RUN")
    observed = result or row["partial"]
    traces = [HopTrace(**t) for t in observed["traces"]]
    depths = tuple(profile.depth(trial.arm, i) for i in range(1, trial.hops + 1))
    if (tuple(t.depth for t in traces) != depths[:len(traces)]
            or any(t.scope != trial.scope.identity or t.versions["dense"] != trial.index for t in traces)
            or len({fingerprint(t.query, t.scope, trial.arm) for t in traces}) != len(traces)
            or row["logical_pairs"] != sum(len(t.pool) for t in traces)
            or row["candidates"] != sum(len(t.bm25) + len(t.dense) for t in traces)):
        raise DataError("INVALID_TRACES")
    if not result:
        return
    prediction = result["prediction"]
    ranking, packed = delivery(trial, traces)
    if digest([ranking, asdict(packed)]) != digest([result["ranking"], result["packed"]]):
        raise DataError("DELIVERY_DRIFT")
    if prediction is not None:
        parsed = parse_prediction(trial, packed, result["response"])
        if prediction != dict(parsed, mode=profile.mode):
            raise DataError("ANSWER_DRIFT")
    if trial.arm not in E7:
        if prediction is None or any(t.decision["source"] == "feedback" for t in traces):
            raise DataError("MISSING_PREDICTION")
        return
    repair = result["feedback"]
    extra = bool(traces and traces[-1].decision["source"] == "feedback")
    limit = {"single": 1, "multi": 2}.get(result["route"], 0)
    if (not 1 <= len(traces) - extra <= limit or result["completed"] != len(traces)
            or result["planned"] != limit + 1 or extra and (not repair or repair["query"] != traces[-1].query)):
        raise DataError("INVALID_ROUTE")
    if repair:
        before = delivery(trial, traces[:-1])[1] if extra else packed
        if repair["prior_mapping"] != before.mapping:
            raise DataError("DELIVERY_DRIFT")
    if result["status"] == "refused":
        if prediction is not None or not result["refusal"] or not repair:
            raise DataError("INVALID_REFUSAL")
    else:
        if not prediction or prediction["error"] or result["refusal"] or not result["reviews"]:
            raise DataError("INVALID_VERIFICATION")
        empty = prediction["answer"].strip().casefold() == "noanswer"
        final = result["reviews"][-1]
        sources = resolve_citations(packed, prediction["citations"], catalog)
        if (result["status"] != ("no_answer" if empty else "answered")
                or final["stage"] != ("verification_after" if extra else "verification")
                or final["status"] != ("no_answer" if empty else "supported")
                or [asdict(s) for s in sources] != final["sources"]):
            raise DataError("INVALID_VERIFICATION")


def _feedback_details(result, catalog, reference):
    reviews = {v["stage"]: v["status"] for v in result["reviews"]}
    trigger = next((k for k, v in reviews.items() if k in ("evidence", "verification")
                    and v not in ("sufficient", "supported", "no_answer")), None)
    repair = result.get("feedback")
    executed = any(t["decision"]["source"] == "feedback" for t in result["traces"])
    changes = None
    if executed and repair and result.get("packed"):
        gold = support_keys(reference, sentence_map(catalog.values()))
        old = mapped_keys(repair["prior_mapping"], catalog)
        new = mapped_keys(result["packed"]["mapping"], catalog)
        changes = dict(added=len(new - old), lost=len(old - new), gold_added=len(gold & (new - old)),
                       gold_lost=len(gold & (old - new)), before=gold <= old, after=gold <= new)
    return dict(reviews=reviews, trigger=trigger, queried=bool(repair), executed=executed,
                changes=changes, refusal=result.get("refusal"))


def _arm(rows, references, scorer, raw, *, pair_profile=None):
    from deeprag.multihop.profile import ADAPTIVE, E7

    catalogs, maps, predictions, details = {}, {}, [], []
    bridge_plans = 0
    for row, ref in zip(rows, references, strict=True):
        key = ref["sample_id"]
        result = row["result"] or {}
        observed = result or row.get("partial", {})
        catalogs[key] = {k: Chunk.parse(c) for t in observed.get("traces", [])
                         for k, c in t["chunks"].items()}
        if pair_profile:
            _paired_result(row, pair_profile, catalogs[key])
        if result and (result["trial"] != row["trial"] or
                       (not raw and result.get("status") != "refused" and result["prediction"]["sample_id"] != key)):
            raise DataError("WRONG_SAMPLE")
        if result and row["trial"]["arm"] in ADAPTIVE:
            limit = {"single": 1, "multi": 2}.get(result.get("route"))
            if (not limit or result["planned"] != limit or not result.get("stop")
                    or not 1 <= len(result["traces"]) == result["completed"] <= limit):
                raise DataError("INVALID_ROUTE")
        if result and not raw and result.get("status") != "refused":
            maps[key] = result["packed"]["mapping"]
            predictions.append(result["prediction"])
        bridge_plans += observed.get("plan_valid") is True and observed["plan"]["kind"] == "bridge"
        details.append(dict(sample_id=key, **evidence(observed, catalogs[key], ref),
                            failure=row["error"], stop=observed.get("stop"),
                            route=observed.get("route"), route_reason=observed.get("route_reason"),
                            first_progress=next((event["reason"] for event in observed.get("progress", [])), None),
                            candidates=row["candidates"], logical_pairs=row["logical_pairs"],
                            seconds=row["seconds"], costs=row["costs"],
                            plan_valid=observed.get("plan_valid"), completed=result.get("completed", 0),
                            binding=(observed.get("binding") or {}).get("status"),
                            fallback=observed.get("route_reason") != "SINGLE_TARGET" and any(
                                d["source"] == "original" for d in observed.get("decisions", [])
                                if observed.get("plan"))))
        if pair_profile:
            prediction = result.get("prediction") or {}
            failure = row["error"] or prediction.get("error")
            status = "technical_failure" if failure else result.get("status", "answered")
            if not failure and prediction.get("answer", "").strip().casefold() == "noanswer":
                status = "no_answer"
            details[-1].update(status=status, failure=failure, tasks=row["tasks"], llm_tokens=row["llm_tokens"],
                               completed=len(observed["traces"]))
            if row["trial"]["arm"] in E7:
                details[-1]["feedback"] = _feedback_details(observed, catalogs[key], ref)
                if row["trial"]["scope"]["split"] == "Smoke":
                    details[-1]["feedback"].update(failed_review=row["failed_review"],
                                                   answer_changed=row["answer_changed"])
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
                                      if rows[0]["trial"]["arm"].startswith(("e5", "e6", "e7")) else 0),
                bridge_fill_rate=ratio(sum(x["binding"] == "found" and x["plan_valid"] is True
                                           for x in details),
                                      bridge_plans),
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
    from deeprag.multihop.profile import ADAPTIVE, E7, Profile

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
    pair = Profile(**data["profile"]) if data["comparison"] in E7 else None
    if pair and pair.mode != data["mode"]:
        raise DataError("UNPAIRED_RUN")
    arms = {name: _arm([group[k] for k in ids], references, scorer, name == "e5_raw",
                       pair_profile=pair)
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
