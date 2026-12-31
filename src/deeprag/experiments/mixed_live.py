"""Frozen Mixed v1. Share document embeddings, never trial journals or answers."""
import argparse
import asyncio
import json
import os
from contextlib import AsyncExitStack, closing
from dataclasses import asdict
from pathlib import Path

from deeprag.config import SETTINGS, dense_plan
from deeprag.data.contracts import DataError, digest, outside_repo, write_json
from deeprag.evaluation.e6_pair import usage
from deeprag.evaluation.routing import load_report

from . import mixed
from .e6_pair import add_batch_commands, prepare_or_run

WORK = mixed.FROZEN.parent / "live"
BATCHES = ("adaptive_natural", "e6_v2_natural")


def _run_id(comparison):
    return "mixed-v1-live-" + comparison


async def _vectors(plan, limits, texts, count):
    import httpx

    from deeprag.experiments.vectorize import approved_batches
    from deeprag.generation.transport import _pool
    from deeprag.multihop.experiment import _key
    from deeprag.retrieval.embedding import MODEL, EmbedContext, EmbeddingAdapter, vector_key
    from deeprag.retrieval.vector_store import VectorStore

    async with AsyncExitStack() as stack:
        def open_context():
            store = stack.enter_context(closing(VectorStore(WORK, digest(plan), limits)))
            return EmbedContext(store, count, approved_batches(plan, store))

        # Opening a new store starts its deadline. Validate dispatch first on a cold start.
        ctx = open_context() if (WORK / "started").exists() else None
        if ctx is None or any(vector_key("document", text) not in ctx.store.cache for text in texts):
            MODEL.verify("embedding")
            key = _key("embedding")
            client = await stack.enter_async_context(httpx.AsyncClient(
                transport=_pool(MODEL, online=True), trust_env=False,
                headers={"Authorization": "Bearer " + key}, timeout=limits.timeout_seconds))
            if ctx is None:
                ctx = open_context()
            ctx.client = client
        vectors = await EmbeddingAdapter().embed(texts, "document", ctx)
        return vectors, ctx.store.events()


def _index(args):
    from deeprag.experiments.ledger import exclusive
    from deeprag.multihop import scope_for
    from deeprag.multihop.experiment import live_profile
    from deeprag.retrieval.dense import DenseIndex
    from deeprag.retrieval.embedding import batches, counter
    from deeprag.retrieval.lite import Lite

    inputs = mixed.live_inputs()
    # project() gives every question the same ordered chunks, with a distinct scope per sample.
    texts = [c.text for c in inputs[0][1]]
    space = live_profile(args.embedding_revision, args.rerank_revision).space
    count, limits = counter(outside_repo(args.encoder)), dense_plan()
    _, groups, items = batches(texts, "document", count, {})
    bound = sum(g["bound"] for g in groups)
    if (len(groups) > limits.max_requests or bound > limits.max_total_tokens
            or any(g["bound"] > limits.tpm for g in groups)):
        raise DataError("DRY_RUN_BUDGET")
    plan = dict(visible=mixed.VISIBLE_DIGEST, space=space, requests=groups, limits=asdict(limits))
    summary = dict(documents=len(items), requests=len(groups), token_bound=bound,
                   max_retries=limits.max_retries, nominal_cny=0)
    if args.action == "plan-index":
        return summary
    if not args.confirmed_free_data:
        raise DataError("ONLINE_NOT_AUTHORIZED")
    outside_repo(WORK).mkdir(parents=True, exist_ok=True)
    with exclusive(WORK):
        vectors, events = asyncio.run(_vectors(plan, limits, texts, count))
        # No model credential may reach the Lite subprocess.
        for model in (SETTINGS.llm, SETTINGS.embedding, SETTINGS.reranker):
            os.environ.pop(model.api_key_env, None)
        with Lite(WORK, build=True) as writer:
            for item, chunks in inputs:
                scope = scope_for("Mixed", "Mixed", item.sample_id, chunks)
                writer.stage(DenseIndex(scope.identity, chunks, vectors, space))
        summary.update(requests=len(events), tokens=sum(e["tokens"] for e in events),
                       retries=sum(e["state"] == "retry" for e in events))
        write_json(WORK / "index.json", summary)
    return summary


def _reports(checksums):
    """Associate the private side only after both runs have produced sealed bundles."""
    refs = mixed.load_references(mixed.FROZEN, mixed.MANIFEST_DIGEST)
    reports, batches = {}, {}
    for comparison, checksum in zip(BATCHES, checksums, strict=True):
        report = load_report(WORK / (comparison + ".json"), checksum, refs)
        if (report["mode"] != "online" or report["comparison"] != comparison
                or report["run"] != _run_id(comparison)):
            raise DataError("INVALID_COMPARISON")
        report["manifest_digest"] = mixed.MANIFEST_DIGEST
        reports[comparison + ".json"] = report
        arms = {name: {k: v for k, v in arm.items() if k not in ("rows", "by_task")}
                for name, arm in report["arms"].items()}
        batches[comparison] = dict(report, arms=arms)
    reports["summary.json"] = dict(batches=batches, inference=usage(batches))
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("plan-index", "index"):
        cmd = commands.add_parser(action)
        cmd.add_argument("--encoder", type=Path, required=True)
        cmd.add_argument("--embedding-revision", required=True)
        cmd.add_argument("--rerank-revision", required=True)
        if action == "index":
            cmd.add_argument("--confirmed-free-data", action="store_true", required=True)
    add_batch_commands(commands, BATCHES, lite=WORK)
    score = commands.add_parser("score")
    score.add_argument("checksums", nargs=2, metavar="CHECKSUM", help=", ".join(BATCHES))
    args = parser.parse_args()
    os.umask(0o077)
    for key in tuple(os.environ):
        if key.startswith("LLM_"):
            del os.environ[key]
    if args.action == "score":
        from deeprag.experiments.ledger import publish

        reports = _reports(args.checksums)
        publish(WORK / "evaluation", reports)
        result = reports["summary.json"]["inference"]
    elif args.action in ("plan-index", "index"):
        result = _index(args)
    else:
        result = prepare_or_run(args, split="Mixed", protocol="Mixed", comparison=args.batch,
                                run=_run_id(args.batch), work=WORK)
    print(json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except DataError as exc:
        raise SystemExit(exc.code) from None
    except Exception as exc:
        raise SystemExit("MIXED_FAILED " + type(exc).__name__) from None
