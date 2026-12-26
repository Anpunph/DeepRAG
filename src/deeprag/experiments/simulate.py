"""Offline B02 comparison. Uses synthetic rankings and one fixed-delay MockTransport per run."""

import argparse
import asyncio
import json
from dataclasses import replace
from pathlib import Path

import httpx

from deeprag.config import SETTINGS, Budget, Settings
from deeprag.data.contracts import DataError, canonical, digest, outside_repo, sample_id, write_json
from deeprag.generation.budget import UNITS, upper_bound
from deeprag.retrieval.chunks import windows

from .concurrent import run_simulation


def synthetic(count: int) -> tuple[dict, list]:
    """A09-compatible visible inputs. No corpus, labels, credentials or network."""
    chunk, = windows("Cards", ("The printed number is the card number.",))
    keys = [sample_id(f"synthetic-{i}") for i in range(count)]
    spec = {"partition": "Smoke", "protocol": "Pooled", "participants": keys}
    scope = digest(spec)
    index = digest([scope, chunk.chunk_id])
    queries = {key: {"question": f"Which card has number {i}?", "scope": scope}
               for i, key in enumerate(keys)}
    chunks = json.loads(canonical([chunk.visible()]))
    bundle = {"queries": queries, "scopes": {
        scope: {"spec": spec, "chunks": chunks, "index_version": index}}}
    rows = [{"sample_id": key, "mode": "retrieval_only", "corpus_version": scope,
             "index_version": index, "ranking": [[chunk.chunk_id, 1.0]], "error": None}
            for key in keys]
    return bundle, rows


def simulation_config(count: int, concurrency: int) -> Settings:
    model = replace(SETTINGS.llm, concurrency=concurrency)
    tokens, cost = upper_bound(model)
    n = count * (1 + model.max_retries)
    # Isolated nominal test limits, never applied to an online session.
    return replace(SETTINGS, llm=model, budget=Budget(n, n * tokens, n * cost / UNITS))


class DelayedResponder:
    def __init__(self, delay: float) -> None:
        self.delay = delay
        self.active = self.peak = 0
        self.seen = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        item = json.loads(body["messages"][1]["content"])["question"]
        self.seen.append(digest(body))
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(self.delay)
            content = {"answer": item.split()[-1].rstrip("?"), "citations": ["S1"]}
            message = {"role": "assistant", "content": json.dumps(content)}
            return httpx.Response(200, json={
                "model": body["model"], "choices": [{"message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 800, "completion_tokens": 100, "total_tokens": 900}})
        finally:
            self.active -= 1


async def compare(folder: Path, count: int = 100, delay: float = .1) -> list[dict]:
    if outside_repo(folder) != folder.absolute() or folder.exists():
        raise DataError("INVALID_BENCHMARK_PATH")
    folder.mkdir(mode=0o700, parents=True)
    bundle, rows = synthetic(count)
    results = []
    for n in (1, 5, 10, 20):
        path = folder / f"c{n}"
        path.mkdir(mode=0o700)
        handler = DelayedResponder(delay)
        outcome = await run_simulation(path, simulation_config(count, n), bundle, rows,
                                       mock=httpx.MockTransport(handler), create=True)
        m = outcome["metrics"]
        if (not m["complete"] or m["attempts"] != count or m["successful"] != count
                or not 1 <= handler.peak <= n or len(set(handler.seen)) != count
                or len(handler.seen) != count or m["retries"]
                or [r["sample_id"] for r in outcome["rows"]] != list(bundle["queries"])
                or [r["answer"] for r in outcome["rows"]] != list(map(str, range(count)))):
            raise DataError("INCOMPLETE_BENCHMARK")
        m.update(peak=handler.peak, delay_seconds=delay, request_set=digest(sorted(handler.seen)))
        if results and any(m[k] != results[0][k] for k in ("results_sha256", "request_set")):
            raise DataError("DIFFERENT_RESULTS")
        m["speedup"] = results[0]["session_seconds"] / m["session_seconds"] if results else 1.0
        results.append(m)
    write_json(folder / "comparison.json", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(compare(args.output)), indent=2))
