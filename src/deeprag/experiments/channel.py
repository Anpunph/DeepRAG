"""A single live, offline worker per retrieval scope or Mock run."""

import json
import os
import select
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from time import monotonic, perf_counter_ns

from deeprag.data.contracts import DataError, canonical
from deeprag.generation.offline import GenerationRequest, GenerationResult, Mock


class Channel:
    def __init__(self, config: dict) -> None:
        self.process = subprocess.Popen(
            [sys.executable, "-B", "-P", "-s", "-m", "deeprag.experiments.channel"],
            env={"PYTHONPATH": str(Path(__file__).resolve().parents[2]),
                 "OPENBLAS_NUM_THREADS": "1"}, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL)
        try:
            self.version = self.call(config)["version"]
        except BaseException:
            self.close()
            raise

    def call(self, payload: dict) -> dict:
        self.process.stdin.write(canonical(payload) + b"\n")
        self.process.stdin.flush()
        deadline = monotonic() + 30
        data = bytearray()
        while not data.endswith(b"\n"):
            if not select.select([self.process.stdout], [], [], max(0, deadline - monotonic()))[0]:
                raise TimeoutError
            block = os.read(self.process.stdout.fileno(), 65536)
            if not block or len(data) > 4_000_000:
                raise DataError("WORKER_PROTOCOL")
            data.extend(block)
        return json.loads(data)

    def generate(self, request: GenerationRequest) -> GenerationResult:
        return GenerationResult(**self.call(asdict(request)))

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()


def _reply(value: dict) -> None:
    sys.stdout.buffer.write(canonical(value) + b"\n")
    sys.stdout.buffer.flush()


def serve() -> None:
    from deeprag.retrieval.bm25 import BM25Index
    from deeprag.retrieval.chunks import Chunk
    from deeprag.retrieval.worker import _deny_io

    sys.addaudithook(_deny_io)
    try:
        open(__file__, "rb").close()
    except PermissionError:
        pass
    else:
        raise DataError("WORKER_NOT_RESTRICTED")
    init = json.loads(sys.stdin.buffer.readline())
    if set(init) == {"corpus_version", "chunks"}:
        engine = BM25Index(init["corpus_version"], tuple(Chunk.parse(x) for x in init["chunks"]))
    elif set(init) == {"mock_version"}:
        engine = Mock(init["mock_version"])
    else:
        raise DataError("UNSAFE_WORKER_INPUT")
    _reply({"version": engine.version})
    for line in sys.stdin.buffer:
        row = json.loads(line)
        if isinstance(engine, Mock):
            if set(row) != set(GenerationRequest.__slots__):
                raise DataError("UNSAFE_GENERATION_INPUT")
            _reply(asdict(engine.generate(GenerationRequest(**row))))
        elif set(row) == {"question", "top_k"}:
            start = perf_counter_ns()
            hits = engine.search(row["question"], row["top_k"])
            elapsed = perf_counter_ns() - start
            _reply({"ranking": [[h.chunk_id, h.score] for h in hits], "ns": elapsed})
        elif set(row) == {"question"}:
            hits = engine.search(row["question"], len(engine.chunks))
            _reply({"ranking": [[h.chunk_id, h.score] for h in hits]})
        else:
            raise DataError("UNSAFE_QUERY_INPUT")


if __name__ == "__main__":
    serve()
