"""Development-only E6/E6-v2 batches. Planning and scoring never dispatch requests."""
import argparse
import asyncio
import json
import os
from dataclasses import asdict, replace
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
N = 100
EXPERIMENT_FEN = 200
MAX_ARM_FEN = EXPERIMENT_FEN // (2 * len(BATCHES))


def _arm_nominal(arm_fen, deployment):
    """Preallocate two independent shares per batch, including resumed attempts."""
    if (type(arm_fen) is not int or not 0 < arm_fen <= MAX_ARM_FEN
            or 2 * arm_fen > deployment.paid_cny * 100):
        raise DataError("INVALID_BUDGET")
    return arm_fen * (UNITS // 100)


def batch_budget(comparison, deployment, seconds, arm_fen):
    """Use the runner's reservation units, including the one allowed safe retry."""
    from deeprag.multihop.ledger import Budget, Cap, quota
    from deeprag.multihop.profile import ARMS, E6_V2, PATHS

    if comparison not in E6_V2:
        raise DataError("INVALID_BUDGET")
    nominal = _arm_nominal(arm_fen, deployment)

    def limit(service, arms):
        cap = quota(comparison, service).times(N * arms)
        return replace(cap, nominal=min(cap.nominal, nominal * arms))

    # The ledger requires the four original E4/E5 keys even when they have no allowance.
    caps = dict.fromkeys(ARMS, Cap(0, 0, 0, 0))
    caps[comparison] = caps[comparison.replace("_v2_", "_")] = limit("all", 1)
    budget = Budget(limit("all", 2), {s: limit(s, 2) for s in PATHS}, caps, seconds)
    budget.validate()
    return budget


def _versions(previous, protocol, deployment, ids):
    """Only project the pinned index versions from an independently verified prior seal."""
    if (previous["mode"] != "online" or previous["comparison"] != "adaptive_natural"
            or previous["ids"] != ids or len(ids) != N or len(set(ids)) != N
            or any(previous["profile"][key] != getattr(deployment, key)
                   for key in ("version", "embedding_revision", "rerank_revision"))):
        raise DataError("CHANGED_BASELINE")
    versions = {}
    for row in previous["samples"]:
        trial = row["trial"]
        if trial["arm"] != "e6_natural":
            continue
        scope = trial["scope"]
        key = trial["item"]["sample_id"]
        if (scope["split"] != "Development" or scope["protocol"] != protocol
                or key in versions or not valid_id(trial["index"])):
            raise DataError("WRONG_SCOPE")
        versions[key] = trial["index"]
    if versions.keys() != set(ids):
        raise DataError("INCOMPLETE_COHORT")
    return versions


def _cases(inputs, protocol, versions, deployment, lite, encoder, scorer):
    """Read vectors from the existing FLAT collection. Never stage or re-embed anything."""
    import numpy as np

    from deeprag.multihop import Resources, Trial, scope_for
    from deeprag.retrieval.dense import DenseIndex

    cases, resources = [], {}
    for item, chunks in inputs:
        scope = scope_for("Development", protocol, item.sample_id, chunks)
        version = versions[item.sample_id]
        if version not in resources:
            rows = lite.client.query("c_" + version, filter="", limit=len(chunks) + 1,
                                     output_fields=["chunk_id", "vector"])
            rows.sort(key=lambda r: r["chunk_id"])
            if [r["chunk_id"] for r in rows] != [c.chunk_id for c in chunks]:
                raise DataError("DENSE_MEMBERSHIP")
            vectors = np.asarray([r["vector"] for r in rows], dtype="<f4")
            index = DenseIndex(scope.identity, chunks, vectors, deployment.space)
            if index.version != version:
                raise DataError("UNPROVEN_SPACE")
            lite.verify(index)
            if not cases:
                resources[version] = Resources.pinned(index, lite, encoder, scorer)
            else:
                resources[version] = replace(cases[0][1], index=index)
        trial = Trial(item, scope, "e6_natural", version, backend="lite", meter="pinned")
        cases.append((trial, resources[version]))
    return cases


def _run_id(batch):
    return "e6v2-dev100-" + batch


def _prepare_or_run(args):
    from deeprag.experiments.ledger import exclusive
    from deeprag.multihop import Bundle
    from deeprag.multihop.experiment import experiment, frozen_inputs, live_profile, preflight
    from deeprag.retrieval.lite import Lite

    protocol, comparison = BATCHES[args.batch]
    deployment = live_profile(args.embedding_revision, args.rerank_revision)
    budget = batch_budget(comparison, deployment, args.seconds, args.arm_fen)
    run = _run_id(args.batch)
    output = WORK / (args.batch + ".json")
    if output.exists() or output.is_symlink():
        raise DataError("ALREADY_SEALED_USE_REPLAY")
    inputs = frozen_inputs("Development", protocol)
    ids = [item.sample_id for item, _ in inputs]
    versions = _versions(Bundle.load(outside_repo(args.previous), args.checksum).data,
                         protocol, deployment, ids)
    online = args.action == "run"
    credentials = {}
    if online:
        if not args.confirmed_free_data or not valid_id(args.approved_binding):
            raise DataError("ONLINE_NOT_AUTHORIZED")
        # The Lite server starts before the dispatcher receives its environment.
        for service in budget.services:
            name = getattr(SETTINGS, service).api_key_env
            credentials[name] = os.environ.pop(name, "")
    with Lite(outside_repo(args.lite)) as lite:
        cases = _cases(inputs, protocol, versions, deployment, lite,
                       outside_repo(args.encoder), outside_repo(args.scorer))
        params = (run, cases, ids, comparison, budget)
        binding, _, _ = preflight(*params, deployment=deployment)
        if not online:
            return dict(batch=args.batch, pairs=N, binding=binding, budget=asdict(budget),
                        nominal_limit_cny=budget.total.nominal / UNITS,
                        experiment_limit_cny=EXPERIMENT_FEN / 100)
        if args.approved_binding != binding:
            raise DataError("ONLINE_NOT_AUTHORIZED")
        outside_repo(WORK).mkdir(parents=True, exist_ok=True)
        with exclusive(WORK):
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
            return dict(batch=args.batch, checksum=bundle.checksum, binding=binding)


def _check_batch(batch, data, ids):
    protocol, comparison = BATCHES[batch]
    if (data["run"] != _run_id(batch) or data["mode"] != "online"
            or data["comparison"] != comparison or data["ids"] != ids
            or len(ids) != N or len(set(ids)) != N or len(data["samples"]) != 2 * N):
        raise DataError("INCOMPLETE_COHORT")
    indexes = []
    arms = [comparison.replace("_v2_", "_"), comparison]
    for pos, row in enumerate(data["samples"]):
        pair, offset = divmod(pos, 2)
        order = arms[::-1] if pair % 2 else arms
        trial = row["trial"]
        if (trial["item"]["sample_id"] != ids[pair]
                or trial["scope"]["split"] != "Development" or trial["scope"]["protocol"] != protocol
                or trial["arm"] != order[offset]
                or bool(row["error"]) != (row["result"] is None)
                or row["result"] is not None and row["result"]["prediction"]["mode"] != "online"):
            raise DataError("UNPAIRED_RUN")
        indexes.append(trial["index"])
    return indexes


def _score(checksums):
    from deeprag.config import CONFIGS
    from deeprag.data.build import _prepare, audit_snapshot
    from deeprag.data.corpus import APPROVED_MANIFEST
    from deeprag.data.freeze import verify_tree
    from deeprag.evaluation.multihop import evaluate
    from deeprag.experiments.ledger import publish
    from deeprag.multihop import Bundle

    outside_repo(WORK)
    target = WORK / "evaluation"
    if target.exists() or target.is_symlink():
        raise DataError("PUBLICATION_CONFLICT")
    # All four checksums must come from the independent run outputs, before reading gold.
    bundles, indexes = {}, {}
    for batch, checksum in zip(BATCHES, checksums, strict=True):
        bundle = Bundle.load(WORK / (batch + ".json"), checksum)
        data = bundle.data
        if not bundles:
            ids = data["ids"]
            identity = digest([data["config"], data["profile"]])
        versions = _check_batch(batch, data, ids)
        protocol, _ = BATCHES[batch]
        if (identity != digest([data["config"], data["profile"]])
                or versions != indexes.setdefault(protocol, versions)):
            raise DataError("CHANGED_BASELINE")
        bundles[batch] = bundle

    audit = audit_snapshot(B03_ROOT, save=False)
    path, plan, files, _ = _prepare(B03_ROOT, audit, CONFIGS.parent / "policies/quarantine-v1.json", 42, {})
    if plan["manifest_digest"] != APPROVED_MANIFEST:
        raise DataError("UNAPPROVED_MANIFEST")
    verify_tree(path, files)
    by_id = {r["sample_id"]: r for r in json.loads(files["private/Development/evaluation.json"])}
    if set(ids) != by_id.keys():
        raise DataError("INCOMPLETE_COHORT")
    refs = [by_id[key] for key in ids]
    summary, results = {}, {}
    for batch, bundle in bundles.items():
        report = evaluate(bundle, refs, B03_ROOT / "upstream/hotpot")
        results[batch + ".json"] = report
        summary[batch] = dict(summarize(report), checksum=bundle.checksum)
    totals = usage(summary)
    results["summary.json"] = dict(batches=summary, usage=totals)
    publish(target, results)
    comparisons = {batch: dict(n=s["paired"]["n"], joint_f1=s["paired"]["metrics"]["joint_f1"],
                               nominal_delta_cny=s["nominal_delta_cny"]) for batch, s in summary.items()}
    return dict(batches=comparisons, usage=totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("plan", "run"):
        cmd = commands.add_parser(action)
        cmd.add_argument("batch", choices=BATCHES)
        for flag in ("previous", "lite", "encoder", "scorer"):
            cmd.add_argument("--" + flag, type=Path, required=True)
        for flag in ("checksum", "embedding-revision", "rerank-revision"):
            cmd.add_argument("--" + flag, required=True)
        cmd.add_argument("--seconds", type=int, required=True)
        cmd.add_argument("--arm-fen", type=int, required=True, choices=range(1, MAX_ARM_FEN + 1))
        if action == "run":
            cmd.add_argument("--approved-binding", required=True)
            cmd.add_argument("--confirmed-free-data", action="store_true", required=True)
    score = commands.add_parser("score")
    score.add_argument("checksums", nargs=4, metavar="CHECKSUM", help=", ".join(BATCHES))
    args = parser.parse_args()
    os.umask(0o077)
    if (any(key.startswith("LLM_") for key in os.environ)
            or args.action != "run" and any(name in os.environ for name in
                                            ("RAG_LLM_API_KEY", "EMBEDDING_API_KEY", "RERANKER_API_KEY"))):
        raise DataError("UNSAFE_ENVIRONMENT")
    result = _score(args.checksums) if args.action == "score" else _prepare_or_run(args)
    print(json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except DataError as exc:
        raise SystemExit(exc.code) from None
    except Exception as exc:
        raise SystemExit("E6_PAIR_FAILED " + type(exc).__name__) from None
