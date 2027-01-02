"""HotpotQA pairs and the Lite runner shared with Mixed."""
import argparse
import asyncio
import json
import os
from dataclasses import asdict, astuple, replace
from pathlib import Path

from deeprag.config import B03_ROOT, SETTINGS
from deeprag.data.contracts import DataError, digest, outside_repo
from deeprag.evaluation.e6_pair import summarize, usage
from deeprag.generation.budget import UNITS
from deeprag.retrieval.chunks import valid_id

BATCHES = {f"{prefix}-{mode}": (protocol, f"e6_v2_{mode}")
           for mode in ("natural", "equal")
           for prefix, protocol in (("d", "Distractor"), ("p", "Pooled"))}
WORK = B03_ROOT / "acceptance/e6-v2-pairs"
E7_BATCHES = {batch: (protocol, comparison.replace("e6_v2_", "e7_"))
              for batch, (protocol, comparison) in BATCHES.items()}
E7_WORK = B03_ROOT / "acceptance/e7-pairs"
E7_SMOKE_BATCHES = {k: v for k, v in E7_BATCHES.items() if v[1] == "e7_natural"}
E7_SMOKE_WORK = B03_ROOT / "acceptance/e7-smoke"


def batch_budget(comparison, count, seconds, *, split="Development", protocol="Distractor"):
    """Sum the runner's per-trial quotas for exactly the scheduled arms."""
    from deeprag.multihop.experiment import schedule
    from deeprag.multihop.ledger import Budget, Cap, quota
    from deeprag.multihop.profile import ARMS, PATHS

    arms = schedule(split, protocol, comparison)

    def arm_cap(arm, service):
        return quota("e7_equal" if comparison == "e7_equal" else arm, service)

    def total(service):
        rows = [astuple(arm_cap(arm, service)) for arm in arms]
        return Cap(*(sum(column) * count for column in zip(*rows, strict=True)))

    caps = dict.fromkeys(ARMS, Cap(0, 0, 0, 0))
    caps.update({arm: arm_cap(arm, "all").times(count) for arm in arms})
    return Budget(total("all"), {s: total(s) for s in PATHS}, caps, seconds)


def _collections(client):
    """Map stored scopes to existing Lite collections."""
    from deeprag.retrieval.lite import collection_name

    names = {}
    for name in client.list_collections():
        logical = name.rstrip("_")
        if (logical.startswith("c_") and valid_id(logical[2:])
                and collection_name(client, logical) == name):
            # Lite stores the same corpus_version on every row of a collection.
            for row in client.query(name, filter="", output_fields=["corpus_version"], limit=1):
                names.setdefault(row["corpus_version"], []).append(name)
    return names


def _cases(inputs, protocol, deployment, lite, encoder, scorer, *, split="Development"):
    import numpy as np

    from deeprag.multihop import Resources, Trial, scope_for
    from deeprag.retrieval.dense import DenseIndex

    collections = _collections(lite.client)
    cases, resources = [], {}
    for item, chunks in inputs:
        scope = scope_for(split, protocol, item.sample_id, chunks)
        key = scope.identity
        if key not in resources:
            for name in collections.get(key, ()):
                rows = lite.client.query(name, filter="", limit=len(chunks) + 1,
                                         output_fields=["chunk_id", "vector"])
                ordered = sorted(rows, key=lambda row: row["chunk_id"])
                vectors = np.asarray([row["vector"] for row in ordered], dtype="<f4")
                index = DenseIndex(key, chunks, vectors, deployment.space)
                if index.name == name.rstrip("_"):
                    lite.verify(index)
                    break
            else:
                raise DataError("UNPROVEN_SPACE")
            if not cases:
                resources[key] = Resources.pinned(index, lite, encoder, scorer)
            else:
                resources[key] = replace(cases[0][1], index=index)
        res = resources[key]
        trial = Trial(item, scope, "e6_natural", res.index.version, backend="lite", meter="pinned")
        cases.append((trial, res))
    return cases


def _suite(e7, smoke):
    if smoke:
        if not e7:
            raise DataError("INVALID_COMPARISON")
        return "Smoke", E7_SMOKE_WORK, E7_SMOKE_BATCHES, "e7-smoke20-"
    if e7:
        return "Development", E7_WORK, E7_BATCHES, "e7-dev100-"
    return "Development", WORK, BATCHES, "e6v2-dev100-"


def prepare_or_run(args, *, split, protocol, comparison, run, work):
    from deeprag.experiments.ledger import exclusive
    from deeprag.multihop.experiment import experiment, frozen_inputs, live_profile, preflight
    from deeprag.retrieval.lite import Lite

    deployment = live_profile(args.embedding_revision, args.rerank_revision)
    output = work / (args.batch + ".json")
    if output.exists() or output.is_symlink():
        raise DataError("ALREADY_SEALED_USE_REPLAY")
    inputs = frozen_inputs(split, protocol)
    ids = [item.sample_id for item, _ in inputs]
    budget = batch_budget(comparison, len(ids), args.seconds, split=split, protocol=protocol)
    online = args.action == "run"
    credentials = {}
    if online:
        # The Lite server starts before the dispatcher receives its environment.
        for service in budget.services:
            name = getattr(SETTINGS, service).api_key_env
            credentials[name] = os.environ.pop(name, "")
    with Lite(outside_repo(args.lite)) as lite:
        cases = _cases(inputs, protocol, deployment, lite,
                       outside_repo(args.encoder), outside_repo(args.scorer), split=split)
        params = (run, cases, ids, comparison, budget)
        if not online:
            binding, _, jobs = preflight(*params, deployment=deployment)
            size = (dict(samples=len(ids), trials=len(jobs)) if split == "Mixed"
                    else dict(pairs=len(ids)))
            return dict(batch=args.batch, **size, binding=binding, budget=asdict(budget),
                        nominal_limit_cny=budget.total.nominal / UNITS)
        outside_repo(work).mkdir(parents=True, exist_ok=True)
        with exclusive(work):
            if output.exists() or output.is_symlink():
                raise DataError("ALREADY_SEALED_USE_REPLAY")
            os.environ.update(credentials)
            try:
                bundle = asyncio.run(experiment(*params, deployment=deployment,
                                                approved_binding=args.approved_binding,
                                                data_and_free_limits_confirmed=args.confirmed_free_data))
            finally:
                for name in credentials:
                    os.environ.pop(name, None)
            bundle.save(output)
            return dict(batch=args.batch, checksum=bundle.checksum, binding=bundle.data["binding"])


def _development_refs(root: Path, manifest_digest: str):
    return _pair_refs(root, manifest_digest, "Development")


def _pair_refs(root: Path, manifest_digest: str, split: str):
    from deeprag.evaluation.evidence import bind_sources
    from deeprag.experiments.retrieval import _read

    manifest = _read(root, "manifest.json", manifest_digest)
    view = f"private/{split}/evaluation.json"
    docs = f"visible/{split}/documents.json"
    return bind_sources(_read(root, view, manifest["files"][view]),
                        _read(root, docs, manifest["files"][docs]))


def _score(checksums, *, e7=False, smoke=False, replay=False):
    from deeprag.data.build import frozen_path
    from deeprag.experiments.online_smoke import FROZEN
    from deeprag.multihop import Bundle

    split, work, batches, prefix = _suite(e7, smoke)
    if len(checksums) != len(batches):
        raise DataError("INCOMPLETE_COHORT")
    outside_repo(work)
    target = work / "evaluation"
    if target.is_symlink() or (not replay and target.exists()):
        raise DataError("PUBLICATION_CONFLICT")
    bundles = {}
    for batch, checksum in zip(batches, checksums, strict=True):
        bundle = Bundle.load(work / (batch + ".json"), checksum)
        data = bundle.data
        if data["mode"] != "online" or data["comparison"] != batches[batch][1]:
            raise DataError("INVALID_COMPARISON")
        if smoke and data["run"] != prefix + batch:
            raise DataError("WRONG_SCOPE")
        if not e7:
            for row in data["samples"]:
                result = row["result"]
                if (bool(row["error"]) != (result is None)
                        or result is not None and result["prediction"]["mode"] != "online"):
                    raise DataError("UNPAIRED_RUN")
        bundles[batch] = bundle

    root = frozen_path(B03_ROOT, SETTINGS.experiment.seed)
    refs = _pair_refs(root, FROZEN, split)
    return _reports(bundles, batches, refs, B03_ROOT / "upstream/hotpot", target,
                    split=split, replay=replay)


def _reports(bundles, batches, refs, scorer, target, *, split="Development", replay=False):
    from deeprag.evaluation.multihop import evaluate
    from deeprag.experiments.ledger import publish, read_json

    summary, results = {}, {}
    for batch, bundle in bundles.items():
        report = evaluate(bundle, refs, scorer)
        if report["split"] != split or report["protocol"] != batches[batch][0]:
            raise DataError("WRONG_SCOPE")
        results[batch + ".json"] = report
        summary[batch] = dict(summarize(report), checksum=bundle.checksum)
    totals = usage(summary)
    results["summary.json"] = dict(batches=summary, usage=totals)
    if replay:
        if any(digest(read_json(target / key)) != digest(value) for key, value in results.items()):
            raise DataError("EVALUATION_DRIFT")
    else:
        publish(target, results)
    comparisons = {batch: dict(n=s["paired"]["n"], joint_f1=s["paired"]["metrics"]["joint_f1"],
                               nominal_delta_cny=s["nominal_delta_cny"]) for batch, s in summary.items()}
    return dict(batches=comparisons, usage=totals)


def add_batch_commands(commands, batches, *, lite=None):
    for action in ("plan", "run"):
        cmd = commands.add_parser(action)
        cmd.add_argument("batch", choices=batches)
        if lite is None:
            cmd.add_argument("--lite", type=Path, required=True)
        else:
            cmd.set_defaults(lite=lite)
        for flag in ("encoder", "scorer"):
            cmd.add_argument("--" + flag, type=Path, required=True)
        for flag in ("embedding-revision", "rerank-revision"):
            cmd.add_argument("--" + flag, required=True)
        cmd.add_argument("--seconds", type=int, required=True)
        if action == "run":
            cmd.add_argument("--approved-binding", required=True)
            cmd.add_argument("--confirmed-free-data", action="store_true", required=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e7", action="store_true", help="Pair E6-v2 with E7")
    parser.add_argument("--smoke", action="store_true", help="With --e7: Smoke d-natural and p-natural only")
    commands = parser.add_subparsers(dest="action", required=True)
    add_batch_commands(commands, BATCHES)
    for action in ("score", "replay"):
        cmd = commands.add_parser(action)
        cmd.add_argument("checksums", nargs="+", metavar="CHECKSUM",
                         help=", ".join(BATCHES) + " (Smoke: first two only)")
    args = parser.parse_args()
    os.umask(0o077)
    for key in tuple(os.environ):
        if key.startswith("LLM_"):
            del os.environ[key]
    if args.action in ("score", "replay"):
        result = _score(args.checksums, e7=args.e7, smoke=args.smoke, replay=args.action == "replay")
    else:
        split, work, batches, prefix = _suite(args.e7, args.smoke)
        if args.batch not in batches:
            raise DataError("INVALID_COMPARISON")
        protocol, comparison = batches[args.batch]
        result = prepare_or_run(args, split=split, protocol=protocol, comparison=comparison,
                                run=prefix + args.batch, work=work)
    print(json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except DataError as exc:
        raise SystemExit(exc.code) from None
    except Exception as exc:
        raise SystemExit("E6_PAIR_FAILED " + type(exc).__name__) from None
