"""Offline routing diagnostics for verified Mixed experiment data, separate from HotpotQA."""
from collections import Counter
from statistics import fmean

from deeprag.data.contracts import DataError
from deeprag.data.mixed import PATHS, TASKS, Label, References, identity

from .paired import ratio

ARMS = {"e6": ("e6_natural",), "e6_v2": ("e6_v2_natural",),
        "e6_v2_natural": ("e6_natural", "e6_v2_natural"),
        "adaptive_natural": ("e4_natural", "e5_natural", "e6_natural")}
FIXED = {"e4_natural": "single", "e5_natural": "multi"}
LIMIT = {"direct": 0, "single": 1, "multi": 2}


def _decision(row: dict) -> tuple[str, int | None]:
    trial, result = row["trial"], row["result"]
    if result is None:
        if not row["error"]:
            raise DataError("MISSING_RESULT")
        return "failure", None  # Unknown work is not a zero-hop decision.
    if (row["error"] or result["trial"] != trial
            or result["prediction"]["sample_id"] != trial["item"]["sample_id"]):
        raise DataError("WRONG_SAMPLE")
    fixed = FIXED.get(trial["arm"])
    route = result.get("route", fixed)
    rounds = result["completed"]
    if (type(rounds) is not int or (route, rounds) not in PATHS or (fixed and fixed != route)
            or type(result["planned"]) is not int or result["planned"] != LIMIT[route]
            or not isinstance(result["traces"], list) or rounds != len(result["traces"])):
        raise DataError("INVALID_ROUTE")
    return route, rounds


def _classify(label: Label, route: str, rounds: int | None) -> str:
    if label.shortest is None:
        return "unresolved"
    if rounds is None:
        return "failure"
    paths = (label.shortest, *label.equivalents)
    if (route, rounds) in paths:
        return "hit"
    if rounds < label.shortest[1]:
        return "missed"
    if rounds > max(n for _, n in paths):
        return "excess"
    return "wrong_route"


def _detail(row: dict, label: Label) -> dict:
    item = row["trial"]["item"]
    route, rounds = _decision(row)
    result = row["result"] or {}
    visible = {(r["title"], r["sent_id"])
               for r in (result.get("packed") or {}).get("mapping", {}).values()}
    detail = dict(sample_id=item["sample_id"], task=label.task, route=route, completed=rounds,
                  failure=row["error"], outcome=_classify(label, route, rounds),
                  expected=label.shortest[0] if label.shortest else None)
    if label.task == "transform":
        prediction = result.get("prediction", {})
        expected = item["question"].removeprefix("Uppercase: ").upper()
        detail["transform_exact"] = not prediction.get("error") and prediction.get("answer") == expected
    elif label.shortest:
        detail["evidence_complete"] = route in ("single", "multi") and set(label.facts) <= visible
    return detail


def _rate(count: int, n: int) -> dict:
    return dict(count=count, n=n, rate=ratio(count, n))


def _summary(rows: list[dict]) -> dict:
    judged = [r for r in rows if r["expected"] is not None]
    n = len(judged)
    matrix = {truth: dict.fromkeys((*LIMIT, "failure"), 0) for truth in LIMIT}
    for r in judged:
        matrix[r["expected"]][r["route"]] += 1
    counts = Counter(r["outcome"] for r in judged)
    needs_retrieval = sum(r["expected"] != "direct" for r in judged)
    rounds = [r["completed"] for r in rows if r["completed"] is not None]
    report = dict(n=len(rows), judged=n, unresolved=len(rows) - n,
                  technical_failures=sum(bool(r["failure"]) for r in rows),
                  confusion=matrix, acceptable_path=_rate(counts["hit"], n),
                  missed_retrieval=_rate(counts["missed"], needs_retrieval),
                  excess_retrieval=_rate(counts["excess"], n),
                  wrong_route=_rate(counts["wrong_route"], n),
                  rounds=dict(n=len(rounds), total=sum(rounds), mean=fmean(rounds) if rounds else None,
                              histogram={str(i): rounds.count(i) for i in range(3)}))
    for field in ("transform_exact", "evidence_complete"):
        values = [r[field] for r in judged if field in r]
        report[field] = _rate(sum(values), len(values))
    return report


def evaluate(data: dict, references: References) -> dict:
    """Call bundle.verify() first. Only consume plain data, without importing the runner."""
    ids, labels = data["ids"], references.labels
    if not ids or len(ids) != len(labels) or set(ids) != set(labels):
        raise DataError("INCOMPLETE_COHORT")
    if data["mode"] != "mock" or data["comparison"] not in ARMS:
        raise DataError("INVALID_COMPARISON")
    groups = {arm: {} for arm in ARMS[data["comparison"]]}
    subjects = {}
    for row in data["samples"]:
        trial = row["trial"]
        arm, item, scope = trial["arm"], trial["item"], trial["scope"]
        key = item["sample_id"]
        if (set(item) != {"sample_id", "question"} or key != identity(item["question"])
                or scope != dict(split="Mixed", protocol="Mixed", owner=key, catalog=references.catalog)):
            raise DataError("WRONG_SCOPE")
        subject = {k: v for k, v in trial.items() if k != "arm"}
        if (arm not in groups or key not in labels or key in groups[arm]
                or subjects.setdefault(key, subject) != subject):
            raise DataError("UNPAIRED_RUN")
        groups[arm][key] = _detail(row, labels[key])
    arms = {}
    for arm, group in groups.items():
        if len(group) != len(ids):
            raise DataError("INCOMPLETE_COHORT")
        rows = [group[key] for key in ids]
        tasks = {task: _summary([r for r in rows if r["task"] == task]) for task in TASKS}
        arms[arm] = dict(**_summary(rows), by_task=tasks, rows=rows)
    return dict(protocol="Mixed", comparison=data["comparison"], arms=arms)
