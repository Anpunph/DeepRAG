"""Offline routing diagnostics for verified Mixed experiment data, separate from HotpotQA."""
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

from deeprag.data.contracts import DataError, digest, outside_repo
from deeprag.data.mixed import PATHS, TASKS, Label, References, identity
from deeprag.generation.budget import UNITS

from .hotpot import diagnose
from .paired import paired_means, ratio

ARMS = {"e6": ("e6_natural",), "e6_v2": ("e6_v2_natural",),
        "e6_v2_natural": ("e6_natural", "e6_v2_natural"),
        "adaptive_natural": ("e4_natural", "e5_natural", "e6_natural")}
FIXED = {"e4_natural": "single", "e5_natural": "multi"}
LIMIT = {"direct": 0, "single": 1, "multi": 2}
SERVICES = ("llm", "embedding", "reranker")
USAGE = ("requests", "tokens", "pairs", "nominal")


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


def _detail(row: dict, refs: References) -> dict:
    item = row["trial"]["item"]
    label = refs.labels[item["sample_id"]]
    route, rounds = _decision(row)
    result = row["result"] or {}
    visible = {(r["title"], r["sent_id"])
               for r in (result.get("packed") or {}).get("mapping", {}).values()}
    detail = dict(sample_id=item["sample_id"], task=label.task, route=route, completed=rounds,
                  retries=row.get("retries", 0), cache_hits=row.get("hits", 0),
                  failure=row["error"], outcome=_classify(label, route, rounds),
                  expected=label.shortest[0] if label.shortest else None)
    prediction = result.get("prediction", {})
    detail["prediction_error"] = prediction.get("error")
    detail["route_reason"] = result.get("route_reason")
    detail["stop"] = result.get("stop")
    if "costs" in row:
        detail["costs"] = row["costs"]
    if label.task == "transform":
        expected = item["question"].removeprefix("Uppercase: ").upper()
        detail["transform_exact"] = not prediction.get("error") and prediction.get("answer") == expected
    elif label.shortest:
        gold = set(label.facts)
        detail["evidence_complete"] = route in ("single", "multi") and gold <= visible
        if rounds == 2 and all("reranked" in t for t in result["traces"]):
            first, second = [{(refs.chunks[k].document_title, i)
                              for k, _ in t["reranked"][:10] for i in refs.chunks[k].sentence_ids}
                             for t in result["traces"]]
            missing = gold - first
            if missing:
                detail["additional_hit"] = bool(missing & second)
        if label.answer is not None:
            key = item["sample_id"]
            answers = {key: prediction["answer"]} if (
                prediction.get("answer") and not prediction.get("error")) else {}
            metrics = diagnose(dict(answer=answers, sp={}), [
                dict(_id=key, answer=label.answer, supporting_facts=label.facts)])["macro"]
            detail.update(answer_em=bool(metrics["em"]), answer_f1=metrics["f1"])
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
                  retries=sum(r["retries"] for r in rows), cache_hits=sum(r["cache_hits"] for r in rows),
                  first_route_accuracy=_rate(sum(matrix[r][r] for r in LIMIT), n),
                  confusion=matrix, acceptable_path=_rate(counts["hit"], n),
                  missed_retrieval=_rate(counts["missed"], needs_retrieval),
                  excess_retrieval=_rate(counts["excess"], n),
                  wrong_route=_rate(counts["wrong_route"], n),
                  rounds=dict(n=len(rounds), total=sum(rounds), mean=fmean(rounds) if rounds else None,
                              histogram={str(i): rounds.count(i) for i in range(3)}))
    for field in ("transform_exact", "evidence_complete", "additional_hit", "answer_em"):
        values = [r[field] for r in judged if field in r]
        report[field] = _rate(sum(values), len(values))
    f1 = [r["answer_f1"] for r in judged if "answer_f1" in r]
    report["answer_f1"] = dict(n=len(f1), mean=fmean(f1) if f1 else None)
    report["prediction_errors"] = sum(bool(r["prediction_error"]) for r in rows)
    report["planning_skipped"] = sum(r["route_reason"] == "SINGLE_LOOKUP" for r in rows)
    if rows and all("costs" in r for r in rows):
        costs = {s: {k: sum(r["costs"][s][k] for r in rows) for k in USAGE} for s in SERVICES}
        report.update(costs=costs, nominal_cny=sum(c["nominal"] for c in costs.values()) / UNITS)
    return report


def evaluate(data: dict, references: References) -> dict:
    """Call bundle.verify() first. Only consume plain data, without importing the runner."""
    ids, labels = data["ids"], references.labels
    if not ids or len(ids) != len(labels) or set(ids) != set(labels):
        raise DataError("INCOMPLETE_COHORT")
    mode = data["mode"]
    if (mode not in ("mock", "online") or data["comparison"] not in ARMS
            or mode == "online" and len(ARMS[data["comparison"]]) == 1):
        raise DataError("INVALID_COMPARISON")
    groups = {arm: {} for arm in ARMS[data["comparison"]]}
    subjects = {}
    for row in data["samples"]:
        trial = row["trial"]
        arm, item, scope = trial["arm"], trial["item"], trial["scope"]
        key = item["sample_id"]
        if mode == "online" and (trial.get("backend") != "lite" or trial.get("meter") != "pinned"):
            raise DataError("INVALID_COMPARISON")
        if row["result"] is not None and row["result"]["prediction"].get("mode", "mock") != mode:
            raise DataError("INVALID_COMPARISON")
        if (set(item) != {"sample_id", "question"} or key != identity(item["question"])
                or scope != dict(split="Mixed", protocol="Mixed", owner=key, catalog=references.catalog)):
            raise DataError("WRONG_SCOPE")
        subject = {k: v for k, v in trial.items() if k != "arm"}
        if (arm not in groups or key not in labels or key in groups[arm]
                or subjects.setdefault(key, subject) != subject):
            raise DataError("UNPAIRED_RUN")
        groups[arm][key] = _detail(row, references)
    arms = {}
    for arm, group in groups.items():
        if len(group) != len(ids):
            raise DataError("INCOMPLETE_COHORT")
        rows = [group[key] for key in ids]
        tasks = {task: _summary([r for r in rows if r["task"] == task]) for task in TASKS}
        arms[arm] = dict(**_summary(rows), by_task=tasks, rows=rows)
    report = dict(protocol="Mixed", mode=mode, comparison=data["comparison"], arms=arms)
    # IDs were aligned above. Technical failures are misses, unresolved labels stay out.
    def compare(base, revised):
        def hits(arm):
            return [dict(acceptable_path=int(r["outcome"] == "hit"),
                         first_route_accuracy=int(r["route"] == r["expected"]))
                    for r in arms[arm]["rows"] if r["expected"] is not None]

        left, right = hits(base), hits(revised)
        return paired_means(left, right) if left else dict(n=0, metrics={})

    if data["comparison"] == "e6_v2_natural":
        report["paired"] = compare("e6_natural", "e6_v2_natural")
    elif data["comparison"] == "adaptive_natural":
        report["paired"] = dict(e6_minus_e4=compare("e4_natural", "e6_natural"),
                                e6_minus_e5=compare("e5_natural", "e6_natural"))
    return report


def load_report(path: Path, checksum: str, refs: References) -> dict:
    """Read Bundle.save output without importing the Linux runtime. Trust the checksum separately."""
    try:
        data = json.loads(outside_repo(path).read_bytes())
        if digest(data) != checksum:
            raise DataError("ARTIFACT_MISMATCH")
        if data["mode"] == "online" and data["profile"]["mode"] != "online":
            raise DataError("INVALID_COMPARISON")
        for row in data["samples"]:
            costs = row["costs"]
            counts = (row.get("hits", 0), row.get("retries", 0))
            if (costs.keys() != set(SERVICES) or any(type(v) is not int or v < 0 for v in counts)
                    or any(c.keys() != set(USAGE) or any(type(v) is not int or v < 0 for v in c.values())
                           for c in costs.values())):
                raise DataError("INVALID_USAGE")
            result = row["result"]
            if result is None:
                continue
            if "mode" not in result["prediction"]:
                raise DataError("INVALID_COMPARISON")
            retrieved = set()
            for i, trace in enumerate(result["traces"], 1):
                ids = [key for key, _ in trace["reranked"]]
                if trace["hop"] != i or len(set(ids)) != len(ids):
                    raise DataError("WRONG_EVIDENCE")
                for key in ids:
                    chunk = refs.chunks.get(key)
                    if chunk is None or digest(trace["chunks"].get(key)) != digest(chunk.visible()):
                        raise DataError("WRONG_EVIDENCE")
                retrieved.update(ids)
            for line in (result["packed"] or {}).get("mapping", {}).values():
                key = line["chunk_id"]
                chunk = refs.chunks.get(key)
                if (key not in retrieved or line["document_id"] != chunk.document_id
                        or line["title"] != chunk.document_title or type(line["sent_id"]) is not int
                        or line["sent_id"] not in chunk.sentence_ids):
                    raise DataError("WRONG_EVIDENCE")
        report = evaluate(data, refs)
        return dict(report, run=data["run"], checksum=checksum)
    except (AttributeError, IndexError, TypeError, ValueError, KeyError):
        raise DataError("INVALID_MIXED_RESULT") from None
