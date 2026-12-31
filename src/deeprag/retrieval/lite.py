"""Local staging and validated read-only search, one collection per scope/version."""
from __future__ import annotations

import re
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from deeprag.data.contracts import DataError, outside_repo

if TYPE_CHECKING:
    from .dense import DenseIndex


def _quoted_id(name: str) -> bool:
    """Lite 2.4.12 embeds the binary collection ID in a single-quoted SQL literal."""
    # GetCollectionId uses Linux libstdc++'s 64-bit std::hash<string> (MurmurHash64A).
    data = name.encode("ascii")
    mask, m = (1 << 64) - 1, 0xC6A4A7935BD1E995
    h = 0xC70F6907 ^ (len(data) * m & mask)
    for offset in range(0, len(data), 8):
        block = data[offset:offset + 8]
        k = int.from_bytes(block, "little")
        if len(block) == 8:
            k = k * m & mask
            k = (k ^ (k >> 47)) * m & mask
        h = (h ^ k) * m & mask
    h = (h ^ (h >> 47)) * m & mask
    h ^= h >> 47
    # Only the final byte of the protobuf varint can be an ASCII quote.
    while h >= 128:
        h >>= 7
    return h == 0x27


def collection_name(client, logical: str) -> str:
    """Keep indexed legacy collections. A schema alone can survive a failed CreateIndex."""
    name = logical
    while _quoted_id(name):
        if name == logical and client.has_collection(name) and client.list_indexes(name):
            break
        name += "_"
    return name


class Lite:
    def __init__(self, directory: Path, *, build: bool = False) -> None:
        from pymilvus import MilvusClient

        if os.environ.get("BIN_PATH") or any(k in os.environ for k in (
                "RAG_LLM_API_KEY", "LLM_API_KEY", "EMBEDDING_API_KEY", "RERANKER_API_KEY")):
            raise DataError("UNSAFE_LITE_ENVIRONMENT")
        path = outside_repo(directory / "flat.db")
        if path != (directory / "flat.db").absolute() or (not build and not path.is_file()):
            raise DataError("INVALID_LITE_PATH")
        self.path = path
        self.build = build
        self.client = MilvusClient(str(path), timeout=30)
        self.ready: dict[str, str] = {}  # Logical index -> verified physical collection.

    def __enter__(self) -> "Lite":
        return self

    def __exit__(self, *exc: object) -> None:
        from milvus_lite.server_manager import server_manager_instance

        self.client.close()
        server_manager_instance.release_server(str(self.path))

    def stage(self, index: DenseIndex) -> None:
        from pymilvus import DataType

        from .dense import DIM, sha

        if not self.build:
            raise DataError("READ_ONLY")
        client = self.client
        name = collection_name(client, index.name)
        if not client.has_collection(name):
            schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
            for key in ("chunk_id", "document_id", "corpus_version", "vector_digest"):
                schema.add_field(key, DataType.VARCHAR, max_length=64, is_primary=key == "chunk_id")
            schema.add_field("vector", DataType.FLOAT_VECTOR, dim=DIM)
            client.create_collection(name, schema=schema)
        if not client.list_indexes(name):
            params = client.prepare_index_params()
            params.add_index(field_name="vector", index_type="FLAT", metric_type="COSINE")
            client.create_index(name, params)
        client.load_collection(name)
        existing = {v["chunk_id"] for v in self._rows(index, name)}
        if existing - index.catalog.keys():
            raise DataError("WRONG_COLLECTION")
        rows = [{"chunk_id": c.chunk_id, "document_id": c.document_id,
                 "corpus_version": index.scope, "vector_digest": sha(v.tobytes()),
                 "vector": v.tolist()}
                for c, v in zip(index.chunks, index.vectors, strict=True) if c.chunk_id not in existing]
        for pos in range(0, len(rows), 256):
            client.upsert(name, rows[pos:pos + 256])
        client.flush(name)
        self.verify(index)

    def _rows(self, index: DenseIndex, name: str | None = None) -> list:
        return self.client.query(name or self.ready[index.name], filter="", limit=len(index.chunks) + 1,
                                 output_fields=["chunk_id", "vector", "document_id",
                                                "corpus_version", "vector_digest"])

    def verify(self, index: DenseIndex) -> None:
        from .dense import sha

        name = collection_name(self.client, index.name)
        meta = self.client.describe_index(name, "vector")
        if meta["index_type"] != "FLAT" or meta["metric_type"] != "COSINE":
            raise DataError("INVALID_FLAT_INDEX")
        self.client.load_collection(name)
        rows = sorted(self._rows(index, name), key=lambda r: r["chunk_id"])
        if len(rows) != len(index.chunks):
            raise DataError("ROW_COUNT")
        for c, v, r in zip(index.chunks, index.vectors, rows, strict=True):
            if (r["chunk_id"] != c.chunk_id or r["document_id"] != c.document_id
                    or r["corpus_version"] != index.scope
                    or r["vector_digest"] != sha(v.tobytes())
                    or np.asarray(r["vector"], dtype="<f4").tobytes() != v.tobytes()):
                raise DataError("READBACK_MISMATCH")
        self.ready[index.name] = name

    def search(self, index: DenseIndex, vector: np.ndarray, k: int) -> list:
        from .dense import matrix

        if (index.name not in self.ready or not re.fullmatch("c_[0-9a-f]{64}", index.name)
                or type(k) is not int or k <= 0):
            raise DataError("UNBOUND_INDEX")
        if not index.chunks:
            return []
        matrix(vector[None, :], 1)
        rows = self.client.search(self.ready[index.name], data=[vector.tolist()], anns_field="vector",
                                  limit=min(k, len(index.chunks)),
                                  search_params={"metric_type": "COSINE", "params": {}})[0]
        return [[r["id"], float(r["distance"])] for r in rows]
