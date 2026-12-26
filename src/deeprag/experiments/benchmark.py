"""Trusted scope binding and measurements for A04–A06. No scoring in the worker."""

import hashlib
import json
import math
import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean
from time import perf_counter_ns

from deeprag.data.contracts import DataError, canonical, digest
from deeprag.data.corpus import Corpus, Item, build_scope
from deeprag.retrieval.bm25 import CONFIG, tokenize
from deeprag.retrieval.worker import REPEATS

PROJECT = Path(__file__).resolve().parents[3]


def code_stamp() -> dict:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=PROJECT, env={}, text=True).strip()

    files = sorted((PROJECT / "src/deeprag").rglob("*.py"))
    files.extend([PROJECT / "pyproject.toml", PROJECT / "uv.lock"])
    hashes = {str(p.relative_to(PROJECT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in files}
    return {"commit": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=all")),
            "files": hashes, "code_digest": digest(hashes), "python": platform.python_version(),
            "platform": platform.platform(), "threads": 1, "concurrency": 1,
            "cache": "index only", "model_calls": 0, "cost": 0}


def distribution(data: list) -> dict:
    if not data:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "max": None}
    values = sorted(data)
    n = len(values)
    return {"n": n, "mean": fmean(values), "p50": values[math.ceil(.50 * n) - 1],
            "p95": values[math.ceil(.95 * n) - 1], "max": values[-1]}


def measure(public: dict, texts: list[str]) -> dict:
    payload = canonical({**public, "queries": texts})
    start = perf_counter_ns()
    process = subprocess.run(
        [sys.executable, "-B", "-s", "-P", "-m", "deeprag.retrieval.worker"],
        input=payload, capture_output=True, timeout=180, cwd=PROJECT,
        env={"PYTHONPATH": str(PROJECT / "src"), "OPENBLAS_NUM_THREADS": "1"})
    if process.returncode:
        raise DataError("WORKER_REJECTED")
    result = json.loads(process.stdout)
    result["worker_ns"] = perf_counter_ns() - start
    return result


def _labels(item: Item, scope: Corpus, facts: list) -> dict:
    # Trusted scoring only. Keep original reference paragraphs independent of retrieval.
    wanted = {title for title, _ in facts}
    originals = {d.document_title: {"position": p, "sentences": d.sentences}
                 for p, d in enumerate(item.documents) if d.document_title in wanted}
    for title, sent_id in facts:
        key, hits = scope.locate(item.sample_id, title, sent_id)
        for cid in hits:
            name, text, aliases = scope.resolve(scope.version, cid, sent_id)
            if (title != name or scope.chunks[cid].document_id != key
                    or originals[title]["sentences"][sent_id] != text
                    or not any(a["sample_id"] == item.sample_id for a in aliases)):
                raise DataError("GOLD_ROUND_TRIP_FAILED")
    return {"sample_id": item.sample_id, "corpus_version": scope.version,
            "origin": item.origin, "question": item.question, "originals": originals,
            "facts": facts}


def run_protocol(name: str, protocol: str, items: list[Item], facts: dict) -> dict:
    groups = [[x] for x in items] if protocol == "Distractor" else [items]
    catalogs, aliases, labels, predictions, events, specs = {}, {}, {}, [], [], {}
    sentence_lengths, chunk_lengths, token_lengths, sizes = [], [], [], []
    counts = Counter()
    for group in groups:
        scope = build_scope(name, protocol, group)
        version = scope.version
        if version in specs:
            raise DataError("DUPLICATE_SCOPE")
        public = scope.public()
        # No labels, participant IDs, per-question source ordering or aliases cross this pipe.
        result = measure(public, [x.question for x in group])
        output = result.pop("rows")
        events.append({"corpus_version": version, **result})
        index_version = result["index_version"]
        catalogs[version] = public["chunks"]
        aliases[version] = scope.aliases
        specs[version] = {"spec": scope.spec, "index_version": index_version,
                          "idf_digest": result["idf_digest"],
                          "mapping_digest": digest(scope.aliases),
                          "postings_digest": digest(sorted(scope.postings.items())),
                          "visible_digest": digest(public["chunks"])}
        for item, row in zip(group, output, strict=True):
            key = item.sample_id
            labels[key] = _labels(item, scope, facts[key])
            predictions.append({"sample_id": key, "corpus_version": version,
                                "index_version": index_version, **row})
        sizes.append(len(scope.aliases))
        counts["documents"] += len(scope.aliases)
        counts["chunks"] += len(scope.chunks)
        counts["sentences"] += len(scope.postings)
        counts["raw_documents"] += sum(len(x.documents) for x in group)
        counts["raw_sentences"] += sum(len(d.sentences) for x in group for d in x.documents)
        counts["raw_chunks"] += sum((len(d.sentences) + 2) // 3 for x in group for d in x.documents)
        for c in scope.chunks.values():
            sentence_lengths.extend(map(len, c.sentences))
            chunk_lengths.append(len(c.sentence_ids))
            token_lengths.append(len(tokenize(c.text)))
    counts["deduplicated"] = counts["raw_documents"] - counts["documents"]
    counts["supporting_facts"] = sum(len(facts[x.sample_id]) for x in items)
    counts["unique_facts"] = sum(len(set(map(tuple, facts[x.sample_id]))) for x in items)
    counts["empty_sentences"] = sentence_lengths.count(0)
    counts["round_trips"] = counts["raw_sentences"]
    counts["document_aliases"] = sum(len(v) > 1 for table in aliases.values() for v in table.values())
    stats = {"scopes": len(events), **counts, "documents_per_scope": distribution(sizes),
             "sentence_chars": distribution(sentence_lengths),
             "chunk_sentences": distribution(chunk_lengths),
             "chunk_tokens": distribution(token_lengths),
             "chunk_size_histogram": dict(Counter(chunk_lengths))}
    return {"specs": specs, "stats": stats, "catalogs": catalogs, "aliases": aliases,
            "labels": labels, "predictions": predictions, "events": events}


def performance(events: list[dict], predictions: list[dict]) -> dict:
    warm = [ns / 1e6 for p in predictions for ns in p["warm_ns"]]
    if len(warm) != len(predictions) * REPEATS:
        raise DataError("MISSING_TIMINGS")
    return {"warm_ms": distribution(warm),
            "warm_success_ms": distribution([ns / 1e6 for p in predictions if not p["error"]
                                             for ns in p["warm_ns"]]),
            "first_ms": distribution([e["first_ns"] / 1e6 for e in events]),
            "cold_build_query_ms": distribution([(e["build_ns"] + e["first_ns"]) / 1e6
                                                  for e in events]),
            "build_ms": sum(e["build_ns"] for e in events) / 1e6,
            "worker_total_s": sum(e["worker_ns"] for e in events) / 1e9,
            "retained_bytes_sum": sum(e["retained_bytes"] for e in events),
            "peak_bytes_max": max(e["peak_bytes"] for e in events),
            "vocabulary": distribution([e["terms"] for e in events]),
            "rebuild_checked": sum(e["rebuild_checked"] for e in events),
            "repeats": REPEATS, "index_config": CONFIG}
