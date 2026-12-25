"""Read-only development interface. No trusted loaders, gold or trace imports."""

import json
from pathlib import Path
from typing import Literal

from .contracts import DataError, digest


def _validate(row: dict, kind: str) -> None:
    if kind == "questions":
        if (set(row) != {"sample_id", "question"} or not isinstance(row["question"], str)
                or not isinstance(row["sample_id"], str) or len(row["sample_id"]) != 64
                or any(c not in "0123456789abcdef" for c in row["sample_id"])):
            raise DataError("UNSAFE_QUESTION")
        return
    if (set(row) != {"document_id", "document_title", "sentences"}
            or not isinstance(row["document_title"], str)
            or not isinstance(row["sentences"], list)):
        raise DataError("UNSAFE_DOCUMENT")
    for i, sent in enumerate(row["sentences"]):
        if (not isinstance(sent, dict) or set(sent) != {"sent_id", "text"}
                or type(sent["sent_id"]) is not int or sent["sent_id"] != i
                or not isinstance(sent["text"], str)):
            raise DataError("UNSAFE_SENTENCE")
    if row["document_id"] != digest({"document_title": row["document_title"],
                                     "sentences": [s["text"] for s in row["sentences"]]}):
        raise DataError("DOCUMENT_ID_MISMATCH")


def read_visible(root: Path, partition: Literal["Smoke", "Development"],
                 kind: Literal["questions", "documents"], seed: int = 42,
                 *, policy: Path | None = None) -> list[dict]:
    if (partition not in ("Smoke", "Development") or type(seed) is not int or seed != 42
            or kind not in ("questions", "documents")):
        raise DataError("ACCESS_DENIED")
    if policy is None:
        raise DataError("POLICY_REQUIRED")
    # The trusted builder verifies the entire version, including the sealed files.
    # This interface receives only the requested, checked public projection.
    from .build import verified_development

    rows = json.loads(verified_development(root, policy, partition, kind))
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise DataError("INVALID_VIEW")
    for row in rows:
        _validate(row, kind)
    return rows
