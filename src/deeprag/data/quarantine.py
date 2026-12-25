"""One pinned exception. Neither input JSON nor caller flags confer approval."""

import json
from dataclasses import dataclass

from .contracts import (
    APPROVED_POLICY, DATASET, REVISION, ROWS, SHA256, SHARD, DataError, digest, sample_id,
)
from .hotpotqa import Audit
from .models import Record

INTEGER_FIELDS = {"sent_id", "sentence_count", "expected_error_records", "expected_error_events"}
TEXT_FIELDS = {"policy_version", "dataset", "dataset_revision", "config", "split",
               "snapshot_digest", "sample_id", "error_code", "decision"}


def _unique(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise DataError("DUPLICATE_POLICY_KEY")
        result[key] = value
    return result


def _invalid_number(_: str) -> None:
    raise DataError("INVALID_POLICY_NUMBER")


def parse_policy(raw: bytes) -> dict:
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique,
                         parse_constant=_invalid_number, parse_float=_invalid_number)
        if type(obj) is not dict or set(obj) != TEXT_FIELDS | INTEGER_FIELDS:
            raise DataError("POLICY_FIELDS")
        if (any(type(obj[k]) is not int for k in INTEGER_FIELDS)
                or any(type(obj[k]) is not str for k in TEXT_FIELDS)):
            raise DataError("POLICY_TYPES")
        if obj["policy_version"] != APPROVED_POLICY[0]:
            raise DataError("UNAPPROVED_POLICY_VERSION")
        if digest(obj) != APPROVED_POLICY[1]:
            raise DataError("UNAPPROVED_POLICY_DIGEST")
    except (UnicodeError, ValueError, RecursionError):
        raise DataError("INVALID_POLICY_JSON") from None
    return obj


def eligibility_digest(ids: list[str]) -> str:
    if len(ids) != len(set(ids)):
        raise DataError("DUPLICATE_ID")
    return digest({"version": "eligibility-v1", "sample_ids": sorted(ids)})


def counts(audit: Audit, approved: int = 0) -> dict:
    summary = audit.summary()
    total = len(audit.rows)
    eligible = len(audit.records)
    errors = summary["error_records"]
    unresolved = errors - approved
    if (total != summary["valid_records"] + errors or unresolved < 0
            or errors != approved + unresolved or total != eligible + approved + unresolved):
        raise DataError("AUDIT_COUNT_MISMATCH")
    return {**summary, "total_records": total, "eligible_records": eligible,
            "approved_quarantined_records": approved, "unresolved_error_records": unresolved}


@dataclass(frozen=True)
class Admission:
    eligible: tuple[Record, ...]
    excluded: str
    statistics: dict
    eligibility_digest: str


def check_coverage(audit: Audit) -> None:
    if len(audit.rows) != ROWS or {row["row_index"] for row in audit.rows} != set(range(ROWS)):
        raise DataError("INCOMPLETE_AUDIT")
    for row in audit.rows:
        if (row["snapshot"], row["shard"], row["layout"]) != (SHA256, SHARD, "hf"):
            raise DataError("AUDIT_SOURCE_MISMATCH")
        if ({e["code"] for e in row["error_events"]} != set(row["errors"])
                or (row["status"] == "ERROR") != bool(row["errors"])):
            raise DataError("INCONSISTENT_EVENTS")
    counts(audit)


def admit(audit: Audit, raw: bytes) -> Admission:
    """Logical validation, called only after the trusted builder checks the file."""
    policy = parse_policy(raw)
    check_coverage(audit)
    if (policy["dataset"], policy["dataset_revision"], policy["config"],
        policy["split"], policy["snapshot_digest"]) != (
            DATASET, REVISION, "distractor", "validation", SHA256):
        raise DataError("POLICY_SOURCE_MISMATCH")
    failed = [r for r in audit.rows if r["errors"]]
    if len(failed) != policy["expected_error_records"]:
        raise DataError("ERROR_RECORD_COUNT_MISMATCH")
    row, = failed
    if len(row["error_events"]) != policy["expected_error_events"]:
        raise DataError("ERROR_EVENT_COUNT_MISMATCH")
    event = {"code": policy["error_code"], "sent_id": policy["sent_id"],
             "sentence_count": policy["sentence_count"]}
    if row["error_events"] != [event] or len(audit.unresolved) != 1:
        raise DataError("ERROR_EVENT_MISMATCH")

    bad, = audit.unresolved
    if (sample_id(bad.original_id) != policy["sample_id"]
            or any(row[k] != v for k, v in vars(bad.origin).items())):
        raise DataError("ERROR_IDENTITY_MISMATCH")

    # Reconcile events with the original label sequence, including repeated pairs.
    if bad.gold is None:
        raise DataError("LABELS_REQUIRED")
    invalid = []
    for title, number in bad.gold.supporting_facts:
        matches = [doc for doc in bad.documents if doc.document_title == title]
        if len(matches) != 1 or type(number) is not int or number < 0:
            raise DataError("EVIDENCE_MAPPING_MISMATCH")
        size = len(matches[0].sentences)
        if number >= size:
            invalid.append((number, size))
    if invalid != [(policy["sent_id"], policy["sentence_count"])]:
        raise DataError("EVIDENCE_MAPPING_MISMATCH")

    expected = {r["row_index"] for r in audit.rows if not r["errors"]}
    if {r.origin.row_index for r in audit.records} != expected:
        raise DataError("INCOMPLETE_AUDIT")
    if any(r.gold is None or (r.origin.snapshot, r.origin.shard, r.origin.layout)
           != (SHA256, SHARD, "hf") for r in audit.records):
        raise DataError("AUDIT_SOURCE_MISMATCH")
    ids = [r.sample_id for r in audit.records]
    if bad.sample_id in ids:
        raise DataError("QUARANTINE_LEAK")
    return Admission(tuple(audit.records), bad.sample_id, counts(audit, 1),
                     eligibility_digest(ids))
