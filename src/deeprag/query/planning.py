"""Two local decisions only. No retrieval, dispatch loop, answer or persistent ledger."""

from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

import httpx

from deeprag.config import CONFIGS
from deeprag.data.contracts import DataError, digest
from deeprag.retrieval.chunks import Chunk

from .bridge import bridge_request, pack_window, resolve
from .constraints import SLOT, allocation, contains, inspect_query, normalize
from .contracts import (
    Anchor, BindingResult, Check, Plan, QueryContext, QueryDecision, Receipt, Step, Window,
)
from .tasks import OfflineTasks, PlanRequest


def _compile(question: str, receipt: Receipt, data: dict) -> Plan:
    kind = data["kind"]
    anchors = tuple(Anchor(**row) for row in data["anchors"])
    by_id = {a.id: a for a in anchors}
    if (len(by_id) != len(anchors) or len({(a.type, normalize(a.text)) for a in anchors})
            != len(anchors) or any(not contains(question, a.text) for a in anchors)):
        raise DataError("INVALID_ANCHOR")
    if not any(a.type in ("relation", "attribute") for a in anchors):
        raise DataError("MISSING_RELATION")
    steps = []
    for i, row in enumerate(data["steps"], 1):
        dependent = kind == "bridge" and i == 2
        if row["id"] != i or row["depends_on"] != ([1] if dependent else []):
            raise DataError("DEPENDENCY_GRAPH")
        if not set(row["anchor_ids"]) <= by_id.keys():
            raise DataError("UNKNOWN_ANCHOR")
        if row["slot"] != (SLOT if dependent else None):
            raise DataError("INVALID_SLOT")
        for text in (row["raw"], row["rewrite"]):
            rest = text.replace(SLOT, "")
            if (text.count(SLOT) != int(dependent) or "{" in rest or "}" in rest
                    or dependent and not contains(text, SLOT)):
                raise DataError("INVALID_SLOT")
        steps.append(Step(i, tuple(row["depends_on"]), tuple(row["anchor_ids"]),
                          row["raw"], row["rewrite"], row["slot"], (), ()))
    if {k for s in steps for k in s.anchor_ids} != by_id.keys():
        raise DataError("ORPHAN_ANCHOR")
    plan = Plan(question, receipt, kind, anchors, tuple(steps))
    checks = allocation(question, kind, anchors, tuple(plan.assigned(s) for s in steps))
    if kind == "simple":
        checks += (Check("SIMPLE_ORIGINAL", "", steps[0].raw == question),)
    evaluated = tuple(replace(s, raw_checks=inspect_query(plan, s, s.raw),
                              rewrite_checks=inspect_query(plan, s, s.rewrite)) for s in steps)
    return replace(plan, steps=evaluated, checks=checks,
                   error=next((c.rule for c in checks if not c.passed), None))


class Planner:
    """The only transport accepted in this phase is an explicit, in-memory HTTP mock."""

    def __init__(self, mock: httpx.MockTransport, folder: Path = CONFIGS) -> None:
        self._tasks = OfflineTasks(mock, folder)

    async def plan(self, question: str) -> Plan:
        result = await self._tasks.exchange(PlanRequest(question))
        if result.error:
            return Plan(question, result.receipt, error=result.error)
        try:
            return _compile(question, result.receipt, result.content)
        except DataError as error:
            return Plan(question, result.receipt, error=error.code)

    async def bind(self, plan: Plan, window: Window) -> BindingResult:
        if type(window) is not Window or plan.kind != "bridge" or plan.error:
            raise DataError("WRONG_WINDOW")
        initial = QueryContext(plan, window.scope, window.strategy)
        if next_query(1, None, initial).query != window.query:
            raise DataError("INVALID_FIRST_STEP")
        request = bridge_request(plan, window)
        if not window.sources:
            return BindingResult(window.identity, "missing", "EMPTY_WINDOW")
        result = await self._tasks.exchange(request)
        if result.error:
            status = "missing" if result.receipt.settled else "fault"
            return BindingResult(window.identity, status, result.error, result.receipt)
        return resolve(plan, window, result.receipt, result.content)


def make_window(context: QueryContext, hits: Sequence[Chunk]) -> Window:
    """Pack a supplied first-hop ranking, without running a retriever."""
    if context.plan.kind != "bridge" or context.plan.error:
        raise DataError("NOT_BRIDGE")
    first = next_query(1, None, context)
    if first.query is None:
        raise DataError("INVALID_FIRST_STEP")
    return pack_window(context, first.query, hits)


def fingerprint(query: str, scope: str, strategy: str) -> str:
    """For cycle protection only. Cache identity must use the exact text."""
    return digest(["visited-v1", scope, strategy, normalize(query)])


def _verify_binding(context: QueryContext, binding: BindingResult) -> None:
    window, plan = context.window, context.plan
    if (window is None or window.identity != binding.window_id
            or window.scope != context.scope or window.strategy != context.strategy
            or window.query != context.visited[0]):
        raise DataError("WRONG_WINDOW")
    request = bridge_request(plan, window)
    if not window.sources:
        if binding != BindingResult(window.identity, "missing", "EMPTY_WINDOW"):
            raise DataError("INVALID_BINDING")
        return
    if (binding.receipt is None or binding.receipt.task != "bridge-v1"
            or binding.receipt.input_digest != digest(asdict(request))):
        raise DataError("INVALID_RECEIPT")
    if binding.status == "found":
        if (not binding.entity or not binding.sources
                or any(s not in window.sources for s in binding.sources)):
            raise DataError("INVALID_BINDING")
        candidate = {"entity": binding.entity, "relation": binding.relation,
                     "refs": [request.prefix + s.ref for s in binding.sources]}
        if binding != resolve(plan, window, binding.receipt,
                              {"status": "found", "candidates": [candidate]}):
            raise DataError("INVALID_BINDING")


def next_query(step: int, binding: BindingResult | None, context: QueryContext) -> QueryDecision:
    """Resolve one planned position. The caller supplies prior texts, never cached rankings."""
    plan = context.plan
    if (type(step) is not int or step not in (1, 2) or type(context.visited) is not tuple
            or not all(type(s) is str and s.strip() for s in
                       (context.scope, context.strategy, *context.visited))
            or plan.receipt.task != "plan-v1"
            or plan.receipt.input_digest != digest(asdict(PlanRequest(plan.question)))):
        raise DataError("INVALID_CONTEXT")
    visited = {fingerprint(q, context.scope, context.strategy) for q in context.visited}
    checks = list(plan.checks)
    path = []
    dependent = plan.kind == "bridge" and step == 2
    complete = not dependent

    def stop(reason: str) -> QueryDecision:
        return QueryDecision(None, "stop", tuple(path), tuple(checks), None, complete, reason)

    def choose(text: str, source: str) -> QueryDecision:
        key = fingerprint(text, context.scope, context.strategy)
        path.append(source)
        if key in visited:
            return stop("DUPLICATE_QUERY")
        return QueryDecision(text, source, tuple(path), tuple(checks), key, complete)

    if not plan.receipt.settled:
        return stop(plan.receipt.fault or "UNSETTLED")
    if plan.error:
        path.append(plan.error)
        if step == 1 and not visited:
            return choose(plan.question, "original")
        return stop("PLAN_FAILED")
    if len(context.visited) != step - 1:
        return stop("INVALID_PROGRESS")
    if step == 2:
        initial = replace(context, visited=(), window=None)
        if next_query(1, None, initial).query != context.visited[0]:
            return stop("WRONG_PREDECESSOR")
    if not dependent and (binding is not None or context.window is not None):
        return stop("UNEXPECTED_BINDING")
    if plan.kind == "simple" and step == 1:
        return choose(plan.question, "original")
    current = plan.steps[step - 1]
    entity = None
    if dependent:
        if binding is None:
            return stop("BINDING_REQUIRED")
        _verify_binding(context, binding)
        if binding.receipt and not binding.receipt.settled:
            return stop(binding.receipt.fault or "UNSETTLED")
        if binding.status == "fault":
            return stop(binding.reason)
        if binding.status != "found":
            path.append(binding.reason)
            return choose(plan.question, "original")
        entity, complete = binding.entity, True

    for source in ("rewrite", "raw"):
        text = getattr(current, source)
        validation = getattr(current, source + "_checks")
        checks.extend(validation)
        if entity is not None:
            text = text.replace(SLOT, entity)
            after = inspect_query(plan, current, text, entity)
            checks.extend(after)
            validation += after
        failed = [c.rule for c in validation if not c.passed]
        if not failed:
            return choose(text, source)
        path.append(source + ":" + ",".join(dict.fromkeys(failed)))
        if plan.kind == "simple":
            return stop("NO_VALID_REWRITE")
    complete = not dependent
    return choose(plan.question, "original")
