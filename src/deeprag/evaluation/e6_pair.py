"""Aggregate a verified E6-v2 HotpotQA evaluation without exporting sample data."""
from collections import Counter

from deeprag.data.contracts import DataError
from deeprag.generation.budget import UNITS

from .paired import ratio


def _rate(count, n):
    return dict(count=count, n=n, rate=ratio(count, n))


def _arm(arm):
    rows = arm["rows"]
    valid = [r for r in rows if not r["failure"]]
    rounds = Counter(r["completed"] for r in valid)
    summary = {k: v for k, v in arm.items() if k not in ("rows", "official")}
    summary.update(official=arm["official"]["metrics"],
                   routes=dict(Counter(r["route"] for r in valid)),
                   stops=dict(Counter(r["stop"] for r in valid)),
                   failures=dict(Counter(r["failure"] for r in rows if r["failure"])),
                   rounds=dict(one=rounds[1], two=rounds[2], unknown=len(rows) - len(valid),
                               total=rounds[1] + 2 * rounds[2]),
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
    return summary


def summarize(report: dict) -> dict:
    """The original paired bootstrap, costs and metrics keep their full denominators."""
    arms = report["arms"]
    if set(arms) not in ({"e6_natural", "e6_v2_natural"}, {"e6_equal", "e6_v2_equal"}):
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
