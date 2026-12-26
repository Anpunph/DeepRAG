"""A fresh interpreter per index. Accept a public scope and plain queries over stdin."""

import json
import sys
import tracemalloc
from time import perf_counter_ns

from deeprag.data.contracts import DataError, canonical, digest

from .bm25 import BM25Index
from .chunks import Chunk

REPEATS = 3


def _deny_io(event: str, args: tuple) -> None:
    if (event in ("open", "os.listdir", "os.scandir", "os.system", "subprocess.Popen")
            or event.startswith("socket.")):
        raise PermissionError("worker I/O denied")


def _timed(index: BM25Index, text: str) -> tuple[list, int, str | None]:
    start = perf_counter_ns()
    try:
        hits = index.search(text, len(index.chunks))
        elapsed = perf_counter_ns() - start
        return [[h.chunk_id, h.score] for h in hits], elapsed, None
    except Exception:
        return [], perf_counter_ns() - start, "SEARCH_FAILED"


def benchmark(request: dict) -> dict:
    if set(request) != {"corpus_version", "chunks", "queries"}:
        raise DataError("UNSAFE_REQUEST")
    texts = request["queries"]
    if type(texts) is not list or not texts or not all(type(t) is str for t in texts):
        raise DataError("INVALID_QUERIES")
    chunks = tuple(Chunk.parse(row) for row in request["chunks"])
    scope = request["corpus_version"]
    start = perf_counter_ns()
    index = BM25Index(scope, chunks)
    build_ns = perf_counter_ns() - start
    cold, first_ns, first_error = _timed(index, texts[0])
    rows = [{"ranking": [], "error": None, "warm_ns": []} for _ in texts]
    for turn in range(REPEATS):
        for i, query in enumerate(texts):
            ranking, ns, error = _timed(index, query)
            row = rows[i]
            row["warm_ns"].append(ns)
            if error or (i == 0 and first_error):
                row.update(error="SEARCH_FAILED", ranking=[])
            if row["error"]:
                continue
            if (i == 0 and cold != ranking) or (turn and row["ranking"] != ranking):
                raise DataError("ORDER_CHANGED")
            row["ranking"] = ranking

    # Measure a separate reconstruction so allocation tracing does not affect latency.
    tracemalloc.start()
    try:
        rebuilt = BM25Index(scope, tuple(reversed(chunks)))
        retained, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    if index.version != rebuilt.version:
        raise DataError("REBUILD_VERSION_MISMATCH")
    for query, row in zip(texts, rows, strict=True):
        if not row["error"]:
            ranking, _, error = _timed(rebuilt, query)
            if error or row["ranking"] != ranking:
                raise DataError("REBUILD_MISMATCH")
    idf = index.backend.idf if index.backend else {}
    return {"rows": rows, "index_version": index.version, "build_ns": build_ns,
            "first_ns": first_ns, "first_error": first_error,
            "retained_bytes": retained, "peak_bytes": peak, "terms": len(idf),
            "idf_digest": digest(idf), "rebuild_checked": sum(not r["error"] for r in rows)}


def main() -> int:
    sys.addaudithook(_deny_io)
    try:
        open(__file__, "rb").close()
    except PermissionError:
        pass
    else:
        return 2
    try:
        result = benchmark(json.loads(sys.stdin.buffer.read()))
        sys.stdout.buffer.write(canonical(result))
    except Exception:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
