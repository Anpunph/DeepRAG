"""Two local decisions only. No retrieval, dispatch loop, answer or persistent ledger."""

import re
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

import httpx

from deeprag.config import CONFIGS
from deeprag.data.contracts import DataError, digest
from deeprag.retrieval.chunks import Chunk

from .bridge import bridge_request, pack_window, resolve
from .constraints import SLOT, contains, inspect_query, normalize, safe
from .contracts import (
    BindingResult, Check, Plan, QueryContext, QueryDecision, Receipt, Step, Window,
)
from .tasks import OfflineTasks, PlanRequest


def _compile(question: str, receipt: Receipt, data: dict) -> Plan:
    kind, names, relation = data["kind"], data["subjects"], data["relation"]
    source = normalize(question)
    if (len(names) != {"bridge": 1, "comparison": 2, "simple": 0}[kind]
            or any(not safe(n) or not contains(source, normalize(n)) for n in names)
            or len(set(map(normalize, names))) != len(names)):
        raise DataError("INVALID_SUBJECT")
    if kind == "bridge":
        if not safe(relation) or normalize(relation) == "none":
            raise DataError("BRIDGE_RELATION")
    elif normalize(relation) != "none":
        raise DataError("UNEXPECTED_BRIDGE")
    steps = []
    for i, key in enumerate(("first", "second"), 1):
        dependent = kind == "bridge" and i == 2
        raw, rewrite = data[key]["raw"], data[key]["rewrite"]
        if kind == "simple" and i == 1:
            raw = rewrite = question
        for text in (raw, rewrite):
            if (text.count(SLOT) != int(dependent) or dependent and not contains(text, SLOT)
                    or not safe(text.replace(SLOT, " "))):
                raise DataError("INVALID_SLOT")
        steps.append(Step(i, (1,) if dependent else (), raw, rewrite, (), ()))
    plan = Plan(question, receipt, kind, tuple(names), relation, tuple(steps))

    def paired_checks(field: str):
        texts = [getattr(step, field) for step in steps]
        checks = [inspect_query(plan, step, text) for step, text in zip(steps, texts)]
        if kind == "comparison":
            # Compare within each variant so a shared transformation (age -> birth date)
            # needs no synonym dictionary. Fall back as a pair, never mix attributes.
            targets = [sorted(re.findall(r"\w+", re.sub(
                r"(?<!\w)" + re.escape(normalize(name)) + r"(?!\w)", " ", normalize(text), count=1)))
                for name, text in zip(names, texts)]
            shared = bool(targets[0]) and targets[0] == targets[1]
            if not shared or not all(c.passed for group in checks for c in group):
                checks = [group + (Check("COMPARISON_TARGET", field, False),) for group in checks]
        return checks

    return replace(plan, steps=tuple(
        replace(step, raw_checks=raw, rewrite_checks=rewrite)
        for step, raw, rewrite in zip(steps, paired_checks("raw"), paired_checks("rewrite"))))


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
            or plan.receipt.task != "plan-v2"
            or plan.receipt.input_digest != digest(asdict(PlanRequest(plan.question)))):
        raise DataError("INVALID_CONTEXT")
    visited = {fingerprint(q, context.scope, context.strategy) for q in context.visited}
    checks = []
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

    sources = ("raw",) if context.strategy == "e5_raw" else ("rewrite", "raw")
    for source in sources:
        text = getattr(current, source)
        validation = getattr(current, source + "_checks")
        if entity is not None:
            text = text.replace(SLOT, entity)
            validation += (Check("FILL_BOUNDARY", entity, contains(text, entity)),
                           Check("UNSAFE_QUERY", "", len(text) <= 512 and safe(text)))
        checks.extend(validation)
        failed = [c.rule for c in validation if not c.passed]
        if not failed:
            return choose(text, source)
        path.append(source + ":" + ",".join(dict.fromkeys(failed)))
    complete = not dependent
    return choose(plan.question, "original")
