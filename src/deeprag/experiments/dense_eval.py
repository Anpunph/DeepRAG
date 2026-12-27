"""Phase 2 retrieval-only run, independent evaluation and read-only replay."""
import argparse
import asyncio
import json
import os
from dataclasses import asdict

from deeprag.config import SETTINGS, dense_plan, load_config
from deeprag.data.contracts import DataError, canonical, digest, write_json
from deeprag.data.corpus import PROTOCOLS, SIZES
from deeprag.evaluation.paired import paired
from deeprag.retrieval.dense import Binding, Retriever, compare
from deeprag.retrieval.embedding import EmbedContext, EmbeddingAdapter, vector_key
from deeprag.retrieval.lite import Lite
from deeprag.retrieval.vector_store import VectorStore

from .benchmark import PROJECT, code_stamp, distribution
from .channel import Channel
from .dense_inputs import BASE, E1, PROFILE, ROOT, SOURCE, Scope, read_sealed, texts, visible
from .ledger import publish, read_json
from .retrieval import _encode, load_run
from .vectorize import approved_batches, indexes, load_plan

RANKS = ROOT / "rankings"
SCORES = ROOT / "evaluation"
SCORE_POLICY = PROJECT / "policies/p201-score-v1.json"


def _receipt() -> tuple[dict, dict]:
    data = load_plan()
    receipt = read_sealed(ROOT, "sealed.json", (ROOT / "receipt").read_text())
    events = receipt["events"]
    done = {row["batch"] for row in events if row["state"] == "success"}
    if (receipt["id"] != digest(data) or done != {digest(g) for g in data["requests"]}
            or len(events) > dense_plan().max_requests
            or sum(r["tokens"] for r in events) > dense_plan().max_total_tokens):
        raise DataError("INCOMPLETE_VECTOR_RUN")
    return data, receipt


async def warm_cache(scopes: list[Scope]) -> dict:
    data, receipt = _receipt()
    store = VectorStore(ROOT, digest(data), dense_plan())
    try:
        before = store.events()
        if before != receipt["events"]:
            raise DataError("INVALID_VECTOR_RECEIPT")
        ctx = EmbedContext(store, len, approved_batches(data, store))
        for role in ("document", "query"):
            inputs = texts(scopes, role)
            if [vector_key(role, x) for x in inputs] != data["positions"][role]:
                raise DataError("POSITION_MISMATCH")
            await EmbeddingAdapter().embed(inputs, role, ctx)
        if store.events() != before:
            raise DataError("UNEXPECTED_CALL")
        return store.cache
    finally:
        store.close()


async def _search(scope: Scope, index, db: Lite, cache: dict, first: dict) -> list:
    engine = Retriever(scope.version, scope.chunks, index.version, dense=index, backend=db)
    channel = Channel({"corpus_version": scope.version,
                       "chunks": [c.visible() for c in scope.chunks]})
    records = []
    try:
        lexical = Retriever(scope.version, scope.chunks, scope.bm25, channel=channel)
        k = dense_plan().depth
        for sample, query in scope.queries:
            binding = Binding(scope.version, index.version, digest(query))
            old = Binding(scope.version, scope.bm25, binding.query)
            vector = cache[vector_key("query", query)]
            if not records:
                db.search(index, vector, k)
                await lexical.search(query, old, k, {"trace": {}})
            bm, trace = {}, {}
            await lexical.search(query, old, k, {"trace": bm})
            hits = await engine.search(query, binding, k, {
                "trace": trace, "vector": vector, "vector_query": binding.query})
            prior = first[digest([scope.version, sample])]
            if (prior["key"] != vector_key("query", query)
                    or prior["raw"] != trace["direct"][str(k)]["raw"]
                    or [[h.chunk_id, h.score] for h in hits] != trace["reference"][:k]):
                raise DataError("RESTART_MISMATCH")
            records.append({"sample_id": sample, "query": binding.query, "corpus_version": scope.version,
                            "index_version": index.version, "error": None, "bm25": bm,
                            "ranking": trace.pop("reference"), "trace": trace,
                            "online_s": prior["batch_started_to_top50_s"]})
    finally:
        channel.close()
    return records


async def retrieve() -> None:
    if RANKS.exists():
        raise DataError("RUN_EXISTS")
    stamp = code_stamp()
    data, receipt = _receipt()
    scopes = visible()
    cache = await warm_cache(scopes)
    bound = indexes(scopes, cache)
    if receipt["build"]["versions"] != {k: i.version for k, i in bound.items()}:
        raise DataError("WRONG_INDEX")
    first = {k: v for group in receipt["queries"].values() for k, v in group.items()}
    files = {}
    with Lite(ROOT) as db:
        for scope in scopes:
            index = bound[scope.version]
            db.verify(index)
            rows = await _search(scope, index, db, cache, first)
            files[scope.version + ".json"] = {"spec": index.spec, "rows": rows}
    if code_stamp()["code_digest"] != stamp["code_digest"]:
        raise DataError("CODE_CHANGED")

    manifest = {"code": stamp, "plan": digest(data), "receipt": digest(receipt),
                "files": {path: digest(raw) for path, raw in files.items()}}
    files["manifest.json"] = manifest
    publish(RANKS, files)
    write_json(ROOT / "active.json", {"ranking_digest": digest(manifest),
                                      "versions": receipt["build"]["versions"]})


def _performance(rows: list) -> dict:
    out = {}
    for key, values in {
        "bm25_50": [r["bm25"]["ns"] for r in rows],
        "flat_50": [r["trace"]["direct"]["50"]["ns"] for r in rows],
        "full_check": [r["trace"]["full_ns"] for r in rows],
        "batch_to_top50": [r["online_s"] * 1e9 for r in rows if r["online_s"] is not None],
    }.items():
        out[key] = distribution([x / 1e6 for x in values])
        if key != "batch_to_top50" and values:
            out[key]["serial_qps"] = 1e9 * len(values) / sum(values)
    out["candidates"] = sum(len(r["ranking"]) for r in rows)
    out["max_abs_error"] = max(r["trace"]["full"]["max_error"] for r in rows)
    out["native_changes"] = {k: sum(bool(r["trace"]["direct"][k]["changes"]) for r in rows)
                             for k in ("10", "50")}
    return out


def validate(record: dict, original: dict, scope: dict, question: str) -> None:
    ranking, trace = record["ranking"], record["trace"]
    if (record["query"] != digest(question) or record["sample_id"] != original["sample_id"]
            or record["bm25"]["ranking"] != original["ranking"][:50]
            or record["corpus_version"] != original["corpus_version"]
            or set(k for k, _ in ranking) != set(scope["catalog"])
            or trace["full"] != compare(trace["raw"], ranking, len(ranking))):
        raise DataError("UNPAIRED_RESULTS")
    for k in ("10", "50"):
        direct = trace["direct"][k]
        expected = compare(direct["raw"], ranking, int(k))
        if any(direct[key] != value for key, value in expected.items()):
            raise DataError("INVALID_NATIVE_RANKING")


def _check_settings(plan: dict) -> None:
    """Check both import-time defaults used by pack() and the current configuration."""
    saved = plan["settings"]
    if (saved.get("effective_config_sha256") != PROFILE
            or digest(saved.get("effective_config")) != PROFILE
            or canonical(SETTINGS.snapshot()) != canonical(saved)
            or canonical(load_config().snapshot()) != canonical(saved)
            or canonical(asdict(dense_plan())) != canonical(plan["limits"])):
        raise DataError("SCORE_CONFIG_MISMATCH")


def _check_reader(manifest: dict) -> None:
    """Only the audited offline reader can score this pre-fix ranking manifest."""
    producer = manifest["code"]
    current = code_stamp()["code_digest"]
    if digest(producer["files"]) != producer["code_digest"]:
        raise DataError("WRONG_COMPARISON")
    if producer["code_digest"] != current:
        if producer["commit"] != BASE or read_json(SCORE_POLICY) != {
                "base": BASE, "ranking_manifest_sha256": digest(manifest),
                "producer_sha256": producer["code_digest"], "reader_sha256": current}:
            raise DataError("WRONG_COMPARISON")


def score(replay: bool) -> dict:
    data, receipt = _receipt()
    _check_settings(data)
    active = read_json(ROOT / "active.json")
    manifest = read_sealed(RANKS, "manifest.json", active["ranking_digest"])
    _check_reader(manifest)
    if (manifest["plan"] != digest(data) or manifest["receipt"] != digest(receipt)
            or data["source"] != E1 or digest(read_json(SOURCE / "checksums.json")) != E1
            or active["versions"] != receipt["build"]["versions"]):
        raise DataError("WRONG_COMPARISON")
    versions = active["versions"]
    expected_files = {version + ".json" for version in versions}
    if set(manifest["files"]) != expected_files:
        raise DataError("INCOMPLETE_RANKINGS")
    files, summary = {}, {}
    for partition in SIZES:
        for protocol in PROTOCOLS:
            folder = f"{partition}/{protocol}"
            meta, labels, scopes, e1, _ = load_run(SOURCE, partition, protocol)
            records = {}
            for version, scope in scopes.items():
                name = version + ".json"
                sealed = read_sealed(RANKS, name, manifest["files"][name])
                if digest(sealed["spec"]) != versions[version]:
                    raise DataError("INDEX_MISMATCH")
                for row in sealed["rows"]:
                    key = row["sample_id"]
                    if key in records or key not in scope["participants"]:
                        raise DataError("DUPLICATE_OR_UNBOUND")
                    records[key] = row
            if set(records) != set(meta["participants"]):
                raise DataError("INCOMPLETE_RUN")
            e2 = [records[k] for k in meta["participants"]]
            for row, base in zip(e2, e1, strict=True):
                validate(row, base, scopes[base["corpus_version"]], labels[row["sample_id"]]["question"])
            metrics, pairs = paired(meta, labels, scopes, e1, e2, versions)
            original = json.loads((SOURCE / "evaluation" / folder / "metrics.json").read_bytes())
            if any(metrics["bm25"][k] != v for k, v in original.items() if k in metrics["bm25"]):
                raise DataError("BM25_REGRESSION")
            metrics["performance"] = _performance(e2)
            summary[folder] = metrics
            files[folder + "/paired.jsonl"] = pairs
            files[folder + "/failures.jsonl"] = [
                r for r in pairs if any(not r[k]["packing"]["complete"] for k in ("bm25", "dense"))]
    files["metrics.json"] = summary
    files["source.json"] = active
    _check_settings(data)
    if replay:
        actual = {p.relative_to(SCORES).as_posix() for p in SCORES.rglob("*") if p.is_file()}
        if actual != set(files) or any((SCORES / k).is_symlink() or
                                      (SCORES / k).read_bytes() != _encode(k, v)
                                      for k, v in files.items()):
            raise DataError("REPLAY_MISMATCH")
    else:
        publish(SCORES, files)
    return {"digest": digest(summary), "pairs": sum(x["dense"]["n"] for x in summary.values()),
            "new_calls": 0, "replay": replay}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["cache", "run", "score", "replay"])
    action = parser.parse_args().action
    os.umask(0o077)
    try:
        if action == "cache":
            print("cached vectors", len(asyncio.run(warm_cache(visible()))))
        elif action == "run":
            asyncio.run(retrieve())
        else:
            print(json.dumps(score(action == "replay")))
    except DataError as exc:
        print(exc.code)
        return 1
    except Exception as exc:
        print("DENSE_RUN_FAILED", type(exc).__name__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
