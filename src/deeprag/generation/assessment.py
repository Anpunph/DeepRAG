"""E7 pre-answer assessment over the exact packed context. No retrieval or answer generation."""
import re
from dataclasses import dataclass

from deeprag.config import SETTINGS
from deeprag.data.contracts import DataError
from deeprag.query.constraints import normalize
from deeprag.query.contracts import Plan, Receipt
from deeprag.query.tasks import EvidenceRequest, OfflineTasks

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


def _finding(row, target, question, lines):
    if row["target"] != target:
        raise DataError("CHECK_TARGET_MISMATCH")
    kind = row["finding"]
    citations = row["citations"]
    refs = tuple(c["ref"] for c in citations)
    quotes = tuple(c["quote"] for c in citations)
    if any(ref not in lines for ref in refs):
        raise DataError("INVALID_REFERENCE")
    if any(quote not in lines[ref] for ref, quote in zip(refs, quotes, strict=True)):
        raise DataError("QUOTE_MISMATCH")
    if kind == "supported" and not refs:
        raise DataError("MISSING_SUPPORT")
    if kind == "conflict":
        # Two copies of one sentence cannot establish opposing claims.
        if (len({normalize(lines[r]) for r in refs}) < 2
                or len({normalize(q) for q in quotes}) < 2):
            raise DataError("MISSING_CONFLICT_SIDES")
    return Finding(target, question, kind, row["detail"], refs, quotes)


async def assess(packed: Packed, tasks: OfflineTasks, plan: Plan | None = None) -> Assessment:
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
    questions = (request.question, *steps)
    targets = ("Q", "1", "2")[:len(questions)]
    if set(request.allowed) != packed.mapping.keys():
        raise DataError("VISIBLE_ID_MISMATCH")
    if not request.context and not request.allowed:
        checks = tuple(Finding(t, q, "empty", "No visible evidence.", (), ())
                       for t, q in zip(targets, questions, strict=True))
        return Assessment("insufficient", checks, None)

    # Reuse the answer projection's marker and context checks, without sending an answer request.
    qwen.build_request(request, SETTINGS)
    lines = dict(re.findall(r"^\[(S[0-9]+)\] (.*)$", request.context, re.M))
    result = await tasks.exchange(EvidenceRequest(request.question, steps, request.context))
    if result.error:
        return Assessment("error", (), result.receipt, result.error)
    try:
        checks = tuple(_finding(row, t, q, lines) for row, t, q in
                       zip(result.content["checks"], targets, questions, strict=True))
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
