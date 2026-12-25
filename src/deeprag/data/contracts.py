"""Stable encodings, the pinned source and local publication primitives."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

DATASET = "hotpotqa/hotpot_qa"
REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
SHARD = "distractor/validation-00000-of-00001.parquet"
URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{SHARD}"
SIZE = 27_452_575
ROWS = 7405
SHA256 = "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
IDENTITY = "sample-v1"
# The approval is pinned independently of the JSON submitted for validation.
APPROVED_POLICY = (
    "quarantine-v1",
    "b47ebe571bf9225b223e2fe30d4e425821b47b3751d7ab8f794ff95c9d8f48be",
)
SOURCE = {
    "dataset": DATASET, "revision": REVISION, "config": "distractor",
    "split": "validation", "file": SHARD, "mode": "labeled",
    "schema_version": "hotpot-v1", "identity_version": IDENTITY,
    "expected_size_bytes": SIZE, "expected_rows": ROWS, "expected_sha256": SHA256,
}


class DataError(Exception):
    """Only controlled reason codes may cross the CLI boundary."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def sample_id(original_id: str) -> str:
    if not isinstance(original_id, str) or not original_id.strip():
        raise DataError("INVALID_ID")
    return digest({"identity_version": IDENTITY, "namespace": DATASET,
                   "original_id": original_id})


def outside_repo(path: Path) -> Path:
    resolved = path.resolve()
    repo = Path(__file__).resolve().parents[3]
    if resolved.is_relative_to(repo) or any(
        (p / ".git").is_file() or (p / ".git" / "HEAD").is_file()
        for p in [resolved, *resolved.parents]
    ):
        raise DataError("DATA_IN_REPOSITORY")
    return resolved


def write_json(path: Path, value: object) -> None:
    outside_repo(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
        tmp.write(canonical(value))
        tmp.close()
        os.replace(tmp.name, path)
