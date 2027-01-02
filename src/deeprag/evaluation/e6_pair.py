"""Aggregate verified HotpotQA pairs without exporting sample data."""
from collections import Counter

from deeprag.data.contracts import DataError
from deeprag.generation.budget import UNITS

from .paired import ratio


def _rate(count, n):
    return dict(count=count, n=n, rate=ratio(count, n))


def _review_validity(rows):
    from deeprag.multihop.experiment import REVIEW_STAGES

    validity = {}
    for stage in REVIEW_STAGES:
        completed = [r for r in rows if stage in r["feedback"]["reviews"]]
        failed = [r for r in rows if r["feedback"]["failed_review"] == stage]
        # Local decisions (e.g. noanswer) need no model. A retry is still one judgment.
        sent = sum(stage in r["tasks"] for r in completed)
        validity[stage] = dict(_rate(len(completed), len(completed) + len(failed)),
                               model=_rate(sent, sent + sum(stage in r["tasks"] for r in failed)),
                               failures=dict(Counter(r["failure"] for r in failed)))
    return validity


def _arm(arm):
    rows = arm["rows"]
    valid = [r for r in rows if not r["failure"] or ("feedback" in r and r["route"])]
    # Paired E7 runs retain completed retrievals even when a later operation failed.
    measured = rows if "status" in rows[0] else valid
    rounds = Counter(r["completed"] for r in measured)
    summary = {k: v for k, v in arm.items() if k not in ("rows", "official")}
    summary.update(official=arm["official"]["metrics"],
                   routes=dict(Counter(r["route"] for r in valid)),
                   stops=dict(Counter(r["stop"] for r in valid)),
                   failures=dict(Counter(r["failure"] for r in rows if r["failure"])),
                   rounds=dict(one=rounds[1], two=rounds[2], unknown=len(rows) - len(measured),
                               total=sum(r["completed"] for r in measured)),
                   bridge_fallbacks=sum(r["first_progress"] == "BRIDGE_FALLBACK" for r in valid))
    for field, reasons in (
        ("title_stop", {"TARGET_TITLE_VISIBLE", "BOTH_SUBJECTS_VISIBLE"}),
        ("body_stop", {"TARGET_ATTRIBUTE_VISIBLE", "BOTH_ATTRIBUTES_VISIBLE"}),
    ):
        stopped = [r for r in valid if r["first_progress"] in reasons]
        summary[field + "_miss"] = _rate(sum(not r["metrics"]["packed"] for r in stopped),
                                        len(stopped))
    skipped = [r for r in valid if r["route_reason"] == "SINGLE_LOOKUP"]
    summary["skip_miss"] = _rate(sum(not r["metrics"]["packed"] for r in skipped), len(skipped))
    if "status" in rows[0]:
        summary["statuses"] = dict(Counter(r["status"] for r in rows))
        summary["rounds"].update(zero=rounds[0], three=rounds[3],
                                 completed_on_failure=sum(r["completed"] for r in rows if r["failure"]))
        summary["tasks"] = dict(Counter(task for r in rows for task in r["tasks"]))
        summary["llm_tokens"] = {k: sum(r["llm_tokens"][k] for r in rows) for k in ("input", "output")}
    if "feedback" in rows[0]:
        records = [r["feedback"] for r in rows]
        changes = [x["changes"] for x in records if x["changes"] is not None]
        summary["feedback"] = dict(
            reviews=dict(Counter(f"{k}/{v}" for x in records for k, v in x["reviews"].items())),
            triggers=dict(Counter(x["trigger"] for x in records if x["trigger"])),
            queried=sum(x["queried"] for x in records), executed=sum(x["executed"] for x in records),
            refusals=dict(Counter(x["refusal"]["reason"] for x in records if x["refusal"])),
            stops=dict(Counter(x["refusal"]["stop"] for x in records if x["refusal"])),
            comparable=len(changes), gains=sum(not x["before"] and x["after"] for x in changes),
            losses=sum(x["before"] and not x["after"] for x in changes),
            sentences={k: sum(x[k] for x in changes) for k in ("added", "lost", "gold_added", "gold_lost")})
        if "failed_review" in records[0]:
            answers = [x["answer_changed"] for x in records if x["answer_changed"] is not None]
            summary["feedback"].update(review_validity=_review_validity(rows),
                                       answer_changes=_rate(sum(answers), len(answers)))
    return summary


def summarize(report: dict) -> dict:
    """The original paired bootstrap, costs and metrics keep their full denominators."""
    arms = report["arms"]
    if set(arms) not in ({"e6_natural", "e6_v2_natural"}, {"e6_equal", "e6_v2_equal"},
                         {"e6_v2_natural", "e7_natural"}, {"e6_v2_equal", "e7_equal"}):
        raise DataError("INVALID_COMPARISON")
    base, revised = sorted(arms)
    before, after = arms[base]["rows"], arms[revised]["rows"]
    if (not before or len(before) != report["paired"]["n"]
            or [r["sample_id"] for r in before] != [r["sample_id"] for r in after]):
        raise DataError("UNPAIRED_RUN")
    gains = losses = opportunities = suspected = 0
    for left, right in zip(before, after, strict=True):
        a, b = left["metrics"]["packed"], right["metrics"]["packed"]
        gains += int(not a and b)
        losses += int(a and not b)
        # HotpotQA has no gold routing path. Isolate an observable regression for review.
        if left["route"] == "multi" and a and right["route"] == "single":
            opportunities += 1
            suspected += not b
    summary = {k: v for k, v in report.items() if k != "arms"}
    if revised.startswith("e7_"):
        summary["status_changes"] = dict(Counter(f"{a['status']}/{b['status']}"
                                                 for a, b in zip(before, after, strict=True)))
    summary.update(arms={name: _arm(value) for name, value in arms.items()},
                   packing_gains=_rate(gains, sum(not r["metrics"]["packed"] for r in before)),
                   packing_losses=_rate(losses, sum(bool(r["metrics"]["packed"]) for r in before)),
                   multi_to_single_miss=_rate(suspected, opportunities),
                   nominal_delta_cny=arms[revised]["nominal_cny"] - arms[base]["nominal_cny"])
    return summary


def usage(batches):
    """Add metered work, never mix answer quality across protocols or budget levels."""
    services = {name: Counter() for name in ("llm", "embedding", "reranker")}
    failures = retries = cache_hits = trials = 0
    for batch in batches.values():
        for arm in batch["arms"].values():
            trials += arm["n"]
            failures += arm["technical_failures"]
            retries += arm["retries"]
            cache_hits += arm["cache_hits"]
            for name, totals in services.items():
                totals.update(arm["costs"][name])
    return dict(trials=trials, failures=failures, retries=retries, cache_hits=cache_hits,
                services=services, nominal_cny=sum(s["nominal"] for s in services.values()) / UNITS,
                paid_cny=None)
