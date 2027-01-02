"""Recheck selected first-stage E7 judgments from the sealed Development run."""
import argparse
import asyncio
import json
import os
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import asdict, replace

from deeprag.config import SETTINGS
from deeprag.data.contracts import DataError, digest, outside_repo
from deeprag.generation.assessment import assess
from deeprag.generation.budget import UNITS, Usage, charge
from deeprag.generation.offline import Prediction, QuestionInput
from deeprag.generation.verification import verify
from deeprag.multihop import Batch, Budget, Bundle, Cap, HopTrace, Scope, Trial, experiment, ledger
from deeprag.multihop.calls import JournalTasks
from deeprag.multihop.ledger import Journal
from deeprag.multihop.profile import ARMS, PATHS, Profile, configuration
from deeprag.multihop.runner import delivery
from deeprag.query.contracts import Check, Plan, Receipt, Step
from deeprag.retrieval.chunks import Chunk

from .e6_pair import E7_WORK

SOURCE = "40ff35a03a08f65966204076ebf5787b7cf9d55d8466ca1c09ff6598579a6452"
RUN = "e7-review-94fea2a-r3"
ARM = "e7_natural"


def _select(data):
    # Disjoint strata in frozen order. No evaluation files or answer scores.
    left = Counter(fields=5, targets=5, other=2, verify=5, pre_ok=1, post_ok=2)
    for row in data["samples"]:
        if row["trial"]["arm"] != ARM:
            continue
        task, error = row["tasks"][-1], row["error"]
        if task == "evidence" and error:
            group = {"OBJECT_FIELDS": "fields", "CHECK_TARGET_MISMATCH": "targets"}.get(error, "other")
        elif task == "verification" and error:
            group = "verify"
        elif task == "verification" and row["result"]["status"] == "answered":
            group = "pre_ok" if left["pre_ok"] else "post_ok"
            task = "evidence" if group == "pre_ok" else "verification"
        else:
            continue
        if left[group]:
            left[group] -= 1
            yield row, task
    if any(left.values()):
        raise DataError("INCOMPLETE_COHORT")


def _history(data, trial, row):
    # The original failed samples omitted their plan and rejected answer. Only
    # read the matching historical journal; never reopen it for dispatch.
    index = data["ids"].index(trial.item.sample_id)
    run = f"p306-{data['run']}-{index}"
    path = ledger.REGISTRY / run / "batch.sqlite"
    marker = ledger.REGISTRY / (run + ".binding")
    if path.is_symlink() or outside_repo(path) != path or marker.is_symlink():
        raise DataError("MISSING_LEDGER")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        (manifest, deadline, raw, checksum), = db.execute("SELECT * FROM batch")
    manifest, state = json.loads(manifest), json.loads(raw)
    binding = digest([manifest, deadline])
    if (marker.read_text("ascii") != binding or manifest["cohort"] != data["binding"]
            or manifest["members"][trial.key] != digest(asdict(trial))
            or digest([binding, state]) != checksum):
        raise DataError("LEDGER_INTEGRITY")
    prefix = trial.key + "/"
    nodes = {k[len(prefix):]: v["output"] for k, v in state["nodes"].items() if k.startswith(prefix)}
    if nodes["sample"] != row:
        raise DataError("ARTIFACT_MISMATCH")
    return nodes


def _plan(obj):
    if not obj:
        return None
    receipt = obj["receipt"]
    steps = [Step(**dict(s, raw_checks=tuple(Check(**c) for c in s["raw_checks"]),
                         rewrite_checks=tuple(Check(**c) for c in s["rewrite_checks"])))
             for s in obj["steps"]]
    return Plan(**dict(obj, steps=tuple(steps),
                       receipt=Receipt(**dict(receipt, usage=Usage(**receipt["usage"])))))


def _job(data, row, task):
    spec = row["trial"]
    trial = Trial(**dict(spec, item=QuestionInput(**spec["item"]), scope=Scope(**spec["scope"])))
    saved = row["result"] or row["partial"]
    traces = [HopTrace(**t) for t in saved["traces"]]
    _, packed = delivery(trial, traces)
    if (trial.arm != ARM or any(t.scope != trial.scope.identity or t.versions["dense"] != trial.index
                                or t.decision["source"] == "feedback" for t in traces)
            or digest(asdict(packed)) != digest(saved["packed"])):
        raise DataError("DELIVERY_DRIFT")
    nodes = _history(data, trial, row)
    if task == "evidence":
        args = dict(packed=packed, plan=_plan(nodes.get("plan")))
    else:
        args = dict(item=trial.item, packed=packed, prediction=Prediction(**nodes["answer"]),
                    catalog={k: Chunk.parse(c) for t in traces for k, c in t.chunks.items()})
    parent = digest([trial.key, task, saved["packed"], nodes.get("plan"), nodes.get("answer")])
    return trial, task, row["error"] or "ok", parent, args


def _budget(count):
    limit = Usage(4096, 0, 522, None)
    total = Cap(1, limit.total, 0, charge(SETTINGS.llm, limit)).times(2 * count)
    zero = Cap(0, 0, 0, 0)
    return Budget(total, {**dict.fromkeys(PATHS, zero), "llm": total},
                  {**dict.fromkeys(ARMS, zero), ARM: total}, 1800)


async def _run(jobs, budget, profile, binding, client):
    members = {t.key: digest(asdict(t)) for t, *_ in jobs}
    batch = Batch._register(RUN, members, budget, profile, binding)
    counts = Counter()
    with ledger.exclusive(batch.root):
        with batch.transaction(jobs[0][0]) as state:
            for history in state["calls"].values():
                for row in history:
                    client.restore(row)
        for trial, task, old, parent, args in jobs:
            journal = Journal(batch, trial)
            with ledger.exclusive(journal.lock):
                journal.recover()
                tasks = JournalTasks(experiment._ExperimentGateway(journal, client, None), task, parent)
                judge = assess if task == "evidence" else verify
                result = await judge(tasks=tasks, **args)
                if not result.receipt or not result.receipt.settled:
                    raise DataError(result.error or "UNSETTLED")
                journal.node(task, parent, asdict(result))
                counts[f"{task}/{old}/{result.error or result.status}"] += 1
    used = {k: v - client.remaining["total"][k] for k, v in asdict(budget.total).items()}
    return dict(outcomes=counts, usage=used, nominal_cny=used["nominal"] / UNITS)


async def _online(jobs, budget, profile, binding):
    SETTINGS.llm.verify("llm")
    experiment._key("llm")
    async with experiment._LiveClient(budget, profile.timeout_seconds) as client:
        return await _run(jobs, budget, profile, binding, client)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    cmd.add_parser("plan")
    run = cmd.add_parser("run")
    run.add_argument("--approved-binding", required=True)
    run.add_argument("--confirmed-free-data", action="store_true", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    data = Bundle.load(outside_repo(E7_WORK / "d-natural.json"), SOURCE).data
    jobs = [_job(data, row, task) for row, task in _select(data)]
    budget = _budget(len(jobs))
    profile = replace(Profile(**data["profile"]), online_requests=budget.total.requests)
    binding = digest([SOURCE, RUN, configuration(), asdict(budget), [j[3] for j in jobs]])
    summary = dict(run=RUN, binding=binding, stages=Counter(j[1] for j in jobs),
                   limit=asdict(budget.total), nominal_limit_cny=budget.total.nominal / UNITS)
    if args.action == "run":
        if args.approved_binding != binding:
            raise DataError("ONLINE_NOT_AUTHORIZED")
        summary.update(asyncio.run(_online(jobs, budget, profile, binding)))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
