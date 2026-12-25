"""Offline trusted builder. Raw audit, eligibility and publication are distinct."""

import time
import unicodedata
from pathlib import Path

from .contracts import (
    APPROVED_POLICY, DATASET, REVISION, SHA256, SOURCE, DataError, canonical, digest,
    outside_repo, write_json,
)
from .freeze import artifacts, publish, verify_tree
from .hotpotqa import Audit, load_snapshot
from .models import Record, content_digests
from .quarantine import Admission, admit, check_coverage, counts, eligibility_digest
from .snapshot import location, verify
from .splits import GROUP_VERSION, NAMES, SPLIT_VERSION, TARGETS, group_normalized, members, split


def audit_root(root: Path) -> Path:
    return outside_repo(root / "trusted" / REVISION / "revalidation-v2")


def audit_snapshot(root: Path, status: dict | None = None, *, save: bool = True) -> Audit:
    status = {} if status is None else status
    status.update(file_verified=False, audit_complete=False, freeze_allowed=False,
                  policy="not_checked", publication="not_run")
    path = location(root)
    try:
        info = verify(path)
        source = path.with_name("source.json")
        if not source.is_file() or source.read_bytes() != canonical(info):
            raise DataError("SOURCE_MANIFEST_MISMATCH")
        status.update(file_verified=True, actual_size_bytes=info["actual_size_bytes"],
                      actual_rows=info["actual_rows"], snapshot_digest=info["snapshot_digest"])
        audit = load_snapshot(root)
        check_coverage(audit)
    except DataError as exc:
        if save:
            write_json(audit_root(root) / "failures" / f"{time.time_ns()}.json",
                       {"code": exc.code, **status})
        raise
    summary = counts(audit)
    status.update(audit_complete=True, **summary)
    if save:
        target = audit_root(root) / "audits" / f"{time.time_ns()}.json"
        write_json(target, {"source": info, "complete": True, "summary": summary,
                            "rows": audit.rows})
        status["audit_path"] = str(target)
    return audit


def task_inputs(seed: int) -> dict:
    """Only inputs participate in location. No results, members or derived digests."""
    if type(seed) is not int:
        raise DataError("INVALID_SEED")
    return {
        **SOURCE, "snapshot_digest": SHA256, "version": "manifest-v2",
        "policy_version": APPROVED_POLICY[0], "quarantine_policy_digest": APPROVED_POLICY[1],
        "eligibility_version": "eligibility-v1", "group_version": GROUP_VERSION,
        "split_version": SPLIT_VERSION, "normalization": "nfkc-casefold-p-space-v1",
        "unicode": unicodedata.unidata_version, "gram_length": 5, "threshold": [17, 20],
        "components": "undirected", "order": "sha256-seed-group-split-v1",
        "allocation": "whole-closest-accept-ties-no-refill-v1", "partitions": NAMES,
        "seed": seed, "targets": TARGETS,
    }


def frozen_path(root: Path, seed: int) -> Path:
    return outside_repo(root) / "frozen" / REVISION / digest(task_inputs(seed))


def plan(records: list[Record], seed: int, snapshot: str = SHA256,
         *, admitted: Admission | None = None) -> tuple[dict, float]:
    candidates = records if admitted is None else admitted.eligible
    start = time.perf_counter()
    grouping = group_normalized((r.sample_id, r.normalized) for r in candidates)
    elapsed = time.perf_counter() - start
    assignment = split(grouping.groups, {r.sample_id for r in candidates}, seed)
    manifest = {
        "version": "manifest-v1", **SOURCE, "snapshot_digest": snapshot,
        **content_digests(records), "split_identity_digest": digest(assignment),
    }
    counts = {p["name"]: len(members(p)) for p in assignment["partitions"]}
    if admitted is not None:
        ids = [k for p in assignment["partitions"] for k in members(p)]
        if (admitted.excluded in ids or len(ids) != admitted.statistics["eligible_records"]
                or eligibility_digest(ids) != admitted.eligibility_digest):
            raise DataError("ELIGIBILITY_MISMATCH")
        manifest.update(version="manifest-v2", policy_version=APPROVED_POLICY[0],
                        quarantine_policy_digest=APPROVED_POLICY[1],
                        eligibility_digest=admitted.eligibility_digest,
                        admission=admitted.statistics, task=task_inputs(seed), counts=counts)
    return {
        "manifest": manifest, "manifest_digest": digest(manifest),
        "assignment": assignment, "counts": counts, "group_audit": grouping.stats,
        "rules": {
            "namespace": DATASET, "unicode": unicodedata.unidata_version,
            "normalization": "NFKC, casefold, Unicode P to space, collapse whitespace",
            "method": "exact + character 5-gram set Jaccard", "threshold": [17, 20],
            "grouping": "undirected connected components",
            "allocation": "hash order, whole groups, closest boundary, accept ties, no refill",
        },
        "sealed": ["Final"],
    }, elapsed


def _prepare(root: Path, audit: Audit, policy: Path | None, seed: int,
             status: dict) -> tuple[Path, dict, dict[str, bytes], float]:
    if policy is None:
        status["policy"] = "absent"
        raise DataError("UNRESOLVED_RECORD_ERRORS" if status["error_records"] else "POLICY_REQUIRED")
    status["policy"] = "rejected"
    if not policy.is_file() or policy.stat().st_size > 16384:
        raise DataError("POLICY_UNAVAILABLE")
    approved = admit(audit, policy.read_bytes())
    status.update(approved.statistics, policy="verified", freeze_allowed=True)
    result, seconds = plan(audit.records + audit.unresolved, seed, admitted=approved)
    if result["group_audit"]["large_group_warnings"]:
        raise DataError("LARGE_GROUP_REVIEW")
    result.update(status="frozen", audit=approved.statistics)
    target = frozen_path(root, seed)
    return target, result, artifacts(result, list(approved.eligible)), seconds


def verified_development(root: Path, policy: Path, partition: str, kind: str) -> bytes:
    """Read-only trusted boundary. Return only the exact bytes verified in this call."""
    if partition not in ("Smoke", "Development") or kind not in ("questions", "documents"):
        raise DataError("ACCESS_DENIED")
    if not frozen_path(root, 42).is_dir():
        raise DataError("FROZEN_UNAVAILABLE")
    status = {}
    audit = audit_snapshot(root, status, save=False)
    target, _, expected, _ = _prepare(root, audit, policy, 42, status)
    verify_tree(target, expected)
    return expected[f"visible/{partition}/{kind}.json"]


def build(root: Path, seed: int = 42, *, diagnostic: bool = False,
          policy: Path | None = None, status: dict | None = None) -> dict:
    status = {} if status is None else status
    audit = audit_snapshot(root, status)
    if diagnostic:
        if policy is not None:
            raise DataError("DIAGNOSTIC_POLICY_CONFLICT")
        records = audit.records + audit.unresolved
        if len(records) != len(audit.rows):
            raise DataError("INCOMPLETE_INPUT")
        result, seconds = plan(records, seed)
        result.update(status="diagnostic", audit=audit.summary())
        target = audit_root(root) / "diagnostics" / f"seed-{seed}"
        expected = {"manifest.json": canonical(result)}
    else:
        target, result, expected, seconds = _prepare(root, audit, policy, seed, status)
    status["publication"] = "blocked"
    outcome = publish(target, expected)
    status.update(publication=outcome, status=result["status"], seed=seed,
                  manifest_path=str(target / "manifest.json"), grouping_seconds=seconds,
                  counts=result["counts"], group_audit=result["group_audit"],
                  manifest_digest=result["manifest_digest"])
    status.update({k: v for k, v in result["manifest"].items() if k.endswith("_digest")})
    write_json(audit_root(root) / "runs" / f"{time.time_ns()}.json", status)
    return status
