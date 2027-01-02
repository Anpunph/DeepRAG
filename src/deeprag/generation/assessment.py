"""E7 pre-answer assessment over the exact packed context. No retrieval or answer generation."""
import re
import unicodedata
from dataclasses import dataclass

from deeprag.config import SETTINGS
from deeprag.data.contracts import DataError, digest
from deeprag.query.contracts import Plan, Receipt
from deeprag.query.tasks import EvidenceRequest
from deeprag.retrieval.chunks import valid_id

from . import qwen
from .offline import Packed


@dataclass(frozen=True)
class Finding:
    target: str
    question: str
    kind: str
    detail: str
    refs: tuple[str, ...]
    quotes: tuple[str, ...]


@dataclass(frozen=True)
class Assessment:
    status: str
    checks: tuple[Finding, ...]
    receipt: Receipt | None
    error: str | None = None

    @property
    def gaps(self) -> tuple[Finding, ...]:
        if self.status == "sufficient":
            return ()
        return tuple(c for c in self.checks if c.kind != "supported")


def visible_lines(packed: Packed) -> dict[str, str]:
    """Check local source bindings without loading the corpus or exposing the map."""
    request = packed.request
    if not isinstance(packed.mapping, dict) or set(request.allowed) != packed.mapping.keys():
        raise DataError("VISIBLE_ID_MISMATCH")
    if not request.context and not request.allowed:
        return {}
    # Reuse the answer projection's marker and context checks without dispatch.
    qwen.build_request(request, SETTINGS)
    if ("context_digest" in packed.stats
            and packed.stats["context_digest"] != digest(request.context)):
        raise DataError("UNMAPPED_EVIDENCE")
    lines, chunks, seen = {}, {}, set()
    heading = None
    for line in request.context.split("\n"):
        marker = re.fullmatch(r"\[(S[0-9]+)\] (.*)", line)
        if not marker:
            heading = line
            continue
        ref, text = marker.groups()
        source = packed.mapping.get(ref)
        if not isinstance(source, dict):
            raise DataError("UNMAPPED_EVIDENCE")
        chunk, doc = source.get("chunk_id"), source.get("document_id")
        title, index = source.get("title"), source.get("sent_id")
        if (not valid_id(chunk) or not valid_id(doc) or type(index) is not int or index < 0
                or type(title) is not str or not title.strip() or heading != f"[{title}]"
                or (doc, index) in seen):
            raise DataError("UNMAPPED_EVIDENCE")
        # A hop leader may recur, but pack visits each chunk's sentences in source order.
        if chunk in chunks:
            owner, name, last = chunks[chunk]
            if (owner, name) != (doc, title) or index <= last:
                raise DataError("UNMAPPED_EVIDENCE")
        chunks[chunk] = doc, title, index
        seen.add((doc, index))
        lines[ref] = text
    if "packed" in packed.stats and list(chunks) != packed.stats["packed"]:
        raise DataError("UNMAPPED_EVIDENCE")
    # Two editions may have the same title and sentence, but only one copy fit.
    if any((row["document_id"], row["sent_id"]) in seen for row in packed.stats.get("skipped", ())):
        raise DataError("UNMAPPED_EVIDENCE")
    return lines


def _claim_key(text: str) -> str:
    # Ignore formatting, but preserve case-sensitive units such as mW and MW.
    return " ".join(unicodedata.normalize("NFC", text.replace("\u200e", "")).split())


def grounded_citations(row, lines):
    """Bind selected IDs to visible originals, checking both sides of a dispute."""
    kind = row["finding"]
    refs = tuple(row["refs"])
    sides = tuple(row["sides"])
    if any(ref not in lines for ref in refs):
        raise DataError("INVALID_REFERENCE")
    if kind in ("supported", "partial", "contradicted") and not refs:
        raise DataError("MISSING_SUPPORT")
    quotes = tuple(lines[r] for r in refs)
    if kind == "conflict":
        # A third sentence establishing a bridge cannot stand in for an opposing side.
        if (len({_claim_key(q) for q in quotes[:2]}) != 2
                or len({_claim_key(q) for q in sides}) != 2):
            raise DataError("MISSING_CONFLICT_SIDES")
        if any(q not in line for q, line in zip(sides, quotes[:2], strict=True)):
            raise DataError("QUOTE_MISMATCH")
        quotes = sides + quotes[2:]
    elif sides:
        raise DataError("QUOTE_MISMATCH")
    return refs, quotes


def _finding(row, target, question, lines):
    refs, quotes = grounded_citations(row, lines)
    return Finding(target, question, row["finding"], row["detail"], refs, quotes)


async def assess(packed: Packed, tasks, plan: Plan | None = None) -> Assessment:
    """Check the original question plus usable plan steps, never a retrieval/bridge window."""
    request = packed.request
    if plan and plan.question != request.question:
        raise DataError("PLAN_QUESTION_MISMATCH")
    if plan and not plan.receipt.settled:
        raise DataError("UNSETTLED")
    # A rejected search rewrite does not invalidate an independently checked raw question.
    steps = ()
    if (plan and not plan.error and plan.kind in ("bridge", "comparison")
            and len(plan.steps) == 2 and all(c.passed for s in plan.steps for c in s.raw_checks)):
        steps = tuple(s.raw for s in plan.steps)
    lines = visible_lines(packed)
    if not lines:
        checks = tuple(Finding(t, q, "empty", "No visible evidence.", (), ())
                       for t, q in zip(("Q", "1", "2"), (request.question, *steps)))
        return Assessment("insufficient", checks, None)

    review = EvidenceRequest(request.question, steps, request.context, tuple(lines))
    result = await tasks.exchange(review)
    if result.error:
        return Assessment("error", (), result.receipt, result.error)
    try:
        rows = result.content["checks"]
        by_target = {row["target"]: row for row in rows}
        targets = review.targets
        if len(by_target) != len(rows) or by_target.keys() != targets.keys():
            raise DataError("CHECK_TARGET_MISMATCH")
        checks = tuple(_finding(by_target[t], t, q, lines) for t, q in targets.items())
    except DataError as exc:
        return Assessment("error", (), result.receipt, exc.code)

    if any(c.kind == "conflict" for c in checks):
        status = "conflict"
    # Q may have a complete direct or alternative path without the planned intermediate.
    elif checks[0].kind == "supported":
        status = "sufficient"
    else:
        status = "insufficient"
    return Assessment(status, checks, result.receipt)
