"""Project only frozen A06 questions and public catalogs into the P2 run."""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from deeprag.config import B03_ROOT, SETTINGS, dense_plan
from deeprag.data.contracts import DataError, digest, outside_repo
from deeprag.data.corpus import APPROVED_MANIFEST, PROTOCOLS, SIZES
from deeprag.retrieval.chunks import Chunk
from deeprag.retrieval.dense import BACKEND, DenseIndex, sha
from deeprag.retrieval.embedding import DOMAIN, NAMESPACE, batches, counter, vector_key

from .benchmark import code_stamp
from .retrieval import load_run

BASE = "26cbe23a62a1b4b58a87e241630e366a9d111c48"
E1 = "d941da637bc94c5a0502a5aa525adaaead71dbe74eeeef32c35bb9d5ba9f4811"
ROOT = B03_ROOT / "runs" / DOMAIN
SOURCE = B03_ROOT / "runs/bm25-v1"
PROFILE = "0a711ba43b2c43fe1d42a6a20a123499669ff385ff6be3dcc179b9decb47d613"


@dataclass(frozen=True)
class Scope:
    partition: str
    protocol: str
    version: str
    bm25: str
    chunks: tuple[Chunk, ...]
    queries: tuple[tuple[str, str], ...]

    def index(self, cache: dict) -> DenseIndex:
        values = np.stack([cache[vector_key("document", c.text)] for c in self.chunks])
        return DenseIndex(self.version, self.chunks, values, NAMESPACE)


def visible() -> list[Scope]:
    if (outside_repo(ROOT) != ROOT or outside_repo(SOURCE) != SOURCE
            or sha((SOURCE / "checksums.json").read_bytes()) != E1
            or SETTINGS.snapshot()["effective_config_sha256"] != PROFILE):
        raise DataError("CHANGED_BASELINE")
    result = []
    for name in SIZES:
        questions = {}
        for protocol in PROTOCOLS:
            manifest, labels, scopes, predictions, _ = load_run(SOURCE, name, protocol)
            if (manifest["participants"] != [p["sample_id"] for p in predictions]
                    or any(p["error"] for p in predictions)):
                raise DataError("E1_INCOMPLETE")
            projected = {i: labels[i]["question"] for i in manifest["participants"]}
            if questions and list(questions.items()) != list(projected.items()):
                raise DataError("MISMATCHED_QUERIES")
            questions = projected
            for version, scope in scopes.items():
                chunks = tuple(sorted(scope["catalog"].values(), key=lambda c: c.chunk_id))
                queries = tuple((k, questions[k]) for k in scope["participants"])
                result.append(Scope(name, protocol, version, scope["index_version"], chunks, queries))
    return result


def texts(scopes: list[Scope], role: str) -> list[str]:
    if role == "document":
        return [c.text for s in scopes for c in s.chunks]
    if role == "query":
        return [q for s in scopes for _, q in s.queries]
    raise DataError("INVALID_ROLE")


def plan(scopes: list[Scope], path: Path) -> dict:
    count, limits = counter(path), dense_plan()
    info, positions, requests = {}, {}, []
    for role in ("document", "query"):
        keys, groups, distinct = batches(texts(scopes, role), role, count, {})
        positions[role] = keys
        requests.extend(groups)
        info[role] = {"positions": len(keys), "unique": len(distinct), "batches": len(groups),
                      "tokens": sum(g["tokens"] for g in groups),
                      "bound": sum(g["bound"] for g in groups)}
    if (len(requests) > limits.max_requests or sum(g["bound"] for g in requests)
            > limits.max_total_tokens or max(g["bound"] for g in requests) > limits.tpm):
        raise DataError("DRY_RUN_BUDGET")
    bindings = [{"partition": s.partition, "protocol": s.protocol, "scope": s.version,
                 "chunks": [c.chunk_id for c in s.chunks], "samples": [k for k, _ in s.queries]}
                for s in scopes]
    return {"domain": DOMAIN, "settings": SETTINGS.snapshot(), "limits": asdict(limits),
            "namespace": NAMESPACE, "source": E1, "manifest": APPROVED_MANIFEST,
            "positions": positions, "bindings": bindings, "requests": requests, "stats": info,
            "backend": BACKEND, "code": code_stamp()}


def read_sealed(folder: Path, name: str, checksum: str) -> dict:
    path = folder / name
    if path.absolute() != outside_repo(path):
        raise DataError("UNSAFE_PATH")
    raw = path.read_bytes()
    if sha(raw) != checksum:
        raise DataError("CORRUPT_ARTIFACT")
    return json.loads(raw)
