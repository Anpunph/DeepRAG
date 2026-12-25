"""Full physical-row audit of official JSON and Hugging Face parallel lists."""

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pyarrow as pa
import pyarrow.parquet as pq

from .contracts import ROWS, SHA256, SHARD, DataError
from .models import Document, Gold, Origin, Record
from .snapshot import location, verified_bytes
from .splits import normalize

Layout = Literal["official", "hf"]
Mode = Literal["labeled", "unlabeled"]


class Errors:
    """Keep each occurrence before aggregating reasons by physical row."""

    def __init__(self) -> None:
        self.events: list[dict] = []

    def add(self, code: str, **detail: int) -> None:
        self.events.append({"code": code, **detail})

    @property
    def codes(self) -> set[str]:
        return {event["code"] for event in self.events}


@dataclass
class Audit:
    rows: list[dict]
    records: list[Record]
    # Preserve structurally readable raw rows with unresolved references only
    # for whole-file diagnostics. They never count as accepted records.
    unresolved: list[Record]

    def summary(self) -> dict:
        errors = Counter(c for row in self.rows for c in row["errors"])
        warnings = Counter(c for row in self.rows for c in row["warnings"])
        return {
            "total_physical_records": len(self.rows),
            "valid_records": len(self.records),
            "error_events": sum(len(r["error_events"]) for r in self.rows),
            "error_records": sum(bool(r["errors"]) for r in self.rows),
            "warning_records": sum(bool(r["warnings"]) for r in self.rows),
            "error_reasons": dict(errors), "warning_reasons": dict(warnings),
        }


def _text(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        value.encode("utf-8")
    except UnicodeError:
        return False
    return True


def _pairs(value: object, layout: Layout, field: str, errors: Errors) -> Iterator[tuple]:
    reason = "CONTEXT" if field == "sentences" else "SUPPORTING_FACTS"
    if layout == "hf":
        if not isinstance(value, dict) or set(value) != {"title", field}:
            errors.add(f"INVALID_{reason}")
            return
        titles, items = value["title"], value[field]
        if not isinstance(titles, list) or not isinstance(items, list):
            errors.add(f"INVALID_{reason}")
        elif len(titles) != len(items):
            errors.add(f"{reason}_LENGTH")
        elif not titles:
            errors.add(f"EMPTY_{reason}")
        else:
            yield from zip(titles, items, strict=True)
    elif not isinstance(value, list) or not value:
        errors.add(f"INVALID_{reason}")
    else:
        for pair in value:
            if isinstance(pair, list) and len(pair) == 2:
                yield pair[0], pair[1]
            else:
                errors.add(f"INVALID_{reason}_PAIR")


def _documents(row: dict, layout: Layout, errors: Errors,
               warnings: set[str]) -> dict[str, Document]:
    docs = {}
    for title, sentences in _pairs(row.get("context"), layout, "sentences", errors):
        if not _text(title) or not title.strip():
            errors.add("INVALID_TITLE")
            continue
        if title in docs:
            errors.add("AMBIGUOUS_TITLE")
        if not isinstance(sentences, list) or not all(_text(s) for s in sentences):
            errors.add("INVALID_SENTENCES")
            continue
        if any(not s.strip() for s in sentences):
            warnings.add("EMPTY_SENTENCE")
        docs[title] = Document(title, tuple(sentences))
    return docs


def _labels(row: dict, layout: Layout, docs: dict[str, Document],
            errors: Errors) -> Gold | None:
    for key in ("answer", "type", "level"):
        if not _text(row.get(key)) or not row[key].strip():
            errors.add(f"INVALID_{key.upper()}")
    facts = []
    for title, index in _pairs(row.get("supporting_facts"), layout, "sent_id", errors):
        if not _text(title) or title not in docs:
            errors.add("MISSING_SUPPORT_TITLE")
        if type(index) is not int or index < 0:
            errors.add("INVALID_SENT_ID")
        elif _text(title) and title in docs and index >= len(docs[title].sentences):
            errors.add("SENT_ID_OUT_OF_BOUNDS", sent_id=index,
                       sentence_count=len(docs[title].sentences))
        facts.append((title, index))
    if errors.codes - {"SENT_ID_OUT_OF_BOUNDS"}:
        return None
    return Gold(row["answer"], tuple(facts), row["type"], row["level"])


def audit(rows: Iterable[object], *, layout: Layout, snapshot: str, shard: str,
          mode: Mode) -> Audit:
    if layout not in ("official", "hf") or mode not in ("labeled", "unlabeled"):
        raise DataError("INVALID_SOURCE_MODE")
    if mode == "unlabeled" and (snapshot == SHA256 or shard == SHARD):
        raise DataError("LABELS_REQUIRED")
    results = []
    candidates = []
    by_id = defaultdict(list)
    for i, row in enumerate(rows):
        origin = Origin(snapshot, shard, i, layout)
        errors, warnings = Errors(), set()
        if not isinstance(row, dict):
            errors.add("INVALID_ROW")
            row = {}
        original_id = row.get("_id" if layout == "official" else "id")
        if not _text(original_id) or not original_id.strip():
            errors.add("INVALID_ID")
        else:
            by_id[original_id].append(i)
        question = row.get("question")
        if not _text(question):
            errors.add("INVALID_QUESTION")
        elif not (normalized := normalize(question)):
            errors.add("EMPTY_NORMALIZED_QUESTION")
        docs = _documents(row, layout, errors, warnings)
        gold = None
        if mode == "labeled":
            gold = _labels(row, layout, docs, errors)
        elif {"answer", "supporting_facts", "type", "level"} & row.keys():
            errors.add("UNEXPECTED_LABELS")
        if not errors.codes - {"SENT_ID_OUT_OF_BOUNDS"}:
            candidates.append(Record(origin, original_id, question, tuple(docs.values()),
                                     gold, normalized))
        results.append({**vars(origin), "errors": sorted(errors.codes),
                        "error_events": errors.events, "warnings": sorted(warnings)})

    for indices in by_id.values():
        if len(indices) > 1:
            for i in indices:
                results[i]["errors"].append("DUPLICATE_ID")
                results[i]["error_events"].append({"code": "DUPLICATE_ID"})
    for result in results:
        result["status"] = ("ERROR" if result["errors"] else
                            "WARNING" if result["warnings"] else "PASS")
    valid = [r for r in candidates if not results[r.origin.row_index]["errors"]]
    unresolved = [r for r in candidates
                  if results[r.origin.row_index]["errors"] == ["SENT_ID_OUT_OF_BOUNDS"]]
    return Audit(results, valid, unresolved)


def load(data: bytes, *, layout: Layout, shard: str, mode: Mode) -> Audit:
    snapshot = hashlib.sha256(data).hexdigest()
    try:
        if layout == "official":
            rows = json.loads(data.decode("utf-8"))
            if not isinstance(rows, list):
                raise DataError("INVALID_JSON_LAYOUT")
        elif layout == "hf":
            parquet = pq.ParquetFile(pa.BufferReader(data))
            rows = (row for batch in parquet.iter_batches(batch_size=256)
                    for row in batch.to_pylist())
        else:
            raise DataError("INVALID_LAYOUT")
        return audit(rows, layout=layout, snapshot=snapshot, shard=shard, mode=mode)
    except (ValueError, UnicodeError, pa.ArrowException, OSError):
        raise DataError("UNREADABLE_FILE") from None


def load_snapshot(root: Path) -> Audit:
    report = load(verified_bytes(location(root)), layout="hf", shard=SHARD, mode="labeled")
    if len(report.rows) != ROWS:
        raise DataError("ROW_COUNT_MISMATCH")
    return report
