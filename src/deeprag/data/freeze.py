"""Canonical views and atomic, no-replacement publication on Linux."""

import ctypes
import hashlib
import json
import os
import tempfile
from pathlib import Path

from .contracts import DataError, canonical, digest, outside_repo
from .models import Record
from .splits import members


def artifacts(result: dict, records: list[Record]) -> dict[str, bytes]:
    """Derive the entire expected tree from trusted inputs, never from stored output."""
    by_id = {r.sample_id: r for r in records}
    files = {}
    for part in result["assignment"]["partitions"]:
        name = part["name"]
        rows = [by_id[k] for k in members(part)]
        files[f"private/{name}/evaluation.json"] = canonical([r.evaluation() for r in rows])
        if name in ("Smoke", "Development"):
            # No candidate membership, provenance or per-question document order.
            files[f"visible/{name}/questions.json"] = canonical([r.visible_question() for r in rows])
            documents = [d.visible() for r in rows for d in r.documents]
            documents.sort(key=lambda d: d["document_id"])
            files[f"visible/{name}/documents.json"] = canonical(documents)
    checksums = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    files["manifest.json"] = canonical({**result, "files": checksums})
    return files


def verify_tree(target: Path, expected: dict[str, bytes]) -> None:
    """Require exact canonical bytes as well as recomputing all stored digests."""
    if not target.is_dir() or target.resolve() != target.absolute():
        raise DataError("FROZEN_UNAVAILABLE")
    required = set(expected)
    for key in expected:
        required.update(str(p) for p in Path(key).parents if p != Path("."))
    actual = set()
    for path in target.rglob("*"):
        name = str(path.relative_to(target))
        if path.is_symlink() or name not in required:
            raise DataError("UNEXPECTED_ARTIFACT")
        actual.add(name)
    if actual != required:
        raise DataError("MISSING_ARTIFACT")
    checksums = {}
    for name, data in expected.items():
        path = target / name
        if not path.is_file() or path.stat().st_size != len(data):
            raise DataError("ARTIFACT_CONFLICT")
        raw = path.read_bytes()
        if raw != data:
            raise DataError("ARTIFACT_CONFLICT")
        if name == "manifest.json":
            stored = json.loads(raw)
            if (digest(stored["manifest"]) != stored["manifest_digest"]
                    or digest(stored["assignment"]) != stored["manifest"]["split_identity_digest"]):
                raise DataError("MANIFEST_CONFLICT")
        else:
            checksums[name] = hashlib.sha256(raw).hexdigest()
    if stored.get("files", {}) != checksums:
        raise DataError("ARTIFACT_CHECKSUM_MISMATCH")


def _rename_once(source: Path, target: Path) -> None:
    # Plain rename can replace an existing empty directory in a publication race.
    libc = ctypes.CDLL(None, use_errno=True)
    if not hasattr(libc, "renameat2"):
        raise DataError("ATOMIC_PUBLICATION_UNAVAILABLE")
    at_fdcwd, noreplace = -100, 1
    if libc.renameat2(at_fdcwd, os.fsencode(source), at_fdcwd, os.fsencode(target), noreplace):
        raise DataError("ATOMIC_PUBLICATION_FAILED")


def publish(target: Path, expected: dict[str, bytes]) -> str:
    outside_repo(target)
    if target.resolve() != target.absolute():
        raise DataError("UNSAFE_ARTIFACT_PATH")
    if target.exists():
        verify_tree(target, expected)
        return "reused"
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".pending-") as temp:
        pending = Path(temp)
        for name, data in expected.items():
            path = pending / name
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with path.open("xb") as output:
                output.write(data)
        verify_tree(pending, expected)
        _rename_once(pending, target)
    verify_tree(target, expected)
    return "published"
