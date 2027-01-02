"""E7 evidence feedback shared by the offline example and paired experiments."""
from contextlib import closing
from dataclasses import asdict

import httpx
from langgraph.graph import END
from langgraph.runtime import Runtime
from langsmith import tracing_context

from deeprag.data.contracts import DataError, digest
from deeprag.generation.assessment import Assessment, assess
from deeprag.generation.offline import Packed, Prediction
from deeprag.generation.verification import Verification, verify
from deeprag.query import QueryDecision, fingerprint
from deeprag.query.tasks import FeedbackRequest, PlanRequest

from . import adaptive, ledger
from .calls import Gateway, JournalTasks
from .ledger import Batch, Journal
from .profile import E7, Trial
from .retrieval import Resources, ScopedBM25
from .runner import Execution, answer, pack_traces, usage


class State(adaptive.State, total=False):
    check: Assessment | Verification
    reviews: list[dict]
    feedback: dict
    refusal: dict


def _review(state: State, ctx: Execution, task: str, parent: str,
            result: Assessment | Verification) -> dict:
    if ctx.gateway.failure or result.error:
        raise DataError(ctx.gateway.failure or result.error)
    row = dict(stage=task, **asdict(result))
    ctx.gateway.journal.node(task, parent, row)
    return dict(parent=digest([parent, row]), check=result, reviews=[*state["reviews"], row])


def _refuse(state: State, stop: str) -> dict:
    last = state["reviews"][-1]
    return dict(refusal=dict(stage=last["stage"], reason=last["status"], stop=stop),
                output=dict(prediction=None))


def _sentences(packed: Packed) -> dict[str, tuple[str, int]]:
    # S numbers are local to one prompt, including when a new sentence reuses an old ID.
    return {ref: (row["document_id"], row["sent_id"]) for ref, row in packed.mapping.items()}


async def _pack(state: State, runtime: Runtime[Execution]) -> dict:
    ctx = runtime.context
    after = bool(state.get("feedback"))
    journal = ctx.gateway.journal
    if not after and journal.batch.experiment:
        # The graph has finished its initial route even if the first review fails.
        plan = state.get("plan")
        journal.node("initial_route", ctx.root, dict(
            route=state["route"], route_reason=state["route_reason"], stop=state["stop"],
            progress=state["progress"], plan_valid=plan.valid if plan else None,
            decisions=[asdict(d) for d in state["decisions"]]))
    parent = digest([state["parent"], [asdict(d) for d in state["decisions"]]])
    ranking, packed = pack_traces(journal, state["traces"], parent, after=after)
    updates = dict(ranking=ranking, packed=packed)
    if after:
        previous, current = _sentences(state["packed"]), _sentences(packed)
        added = set(current.values()) - set(previous.values())
        if not added:
            return dict(updates, **_refuse(state, "NO_NEW_EVIDENCE"))
    task = "evidence_after" if after else "evidence"
    parent = digest([parent, asdict(packed)])
    journal.begin(task, parent)
    result = await assess(packed, JournalTasks(ctx.gateway, task, parent), state.get("plan"))
    updates.update(_review(state, ctx, task, parent, result))
    if after and state["check"].status == "conflict" and result.status == "sufficient":
        disputed = {previous[ref] for gap in state["check"].gaps if gap.kind == "conflict"
                    for ref in gap.refs}
        # If a side disappeared, Q must actually rely on new evidence in the reassessment.
        if not disputed.issubset(current.values()) and not any(
                current[ref] in added for ref in result.checks[0].refs):
            updates.update(_refuse(state, "CONFLICT_EVIDENCE_DROPPED"))
    return updates


async def _answer(state: State, runtime: Runtime[Execution]) -> dict:
    if state["route"] == "direct":
        return await adaptive._answer(state, runtime)
    ctx, packed = runtime.context, state["packed"]
    after = bool(state.get("feedback"))
    output = await answer(ctx.gateway, packed, state["parent"], after=after)
    prediction = Prediction(**output["prediction"])
    parent = digest([state["parent"], output["prediction"]])
    task = "verification_after" if after else "verification"
    ctx.gateway.journal.begin(task, parent)
    result = await verify(state["trial"].item, packed, prediction, ctx.resources.index.catalog,
                          JournalTasks(ctx.gateway, task, parent))
    return dict(output=output, **_review(state, ctx, task, parent, result))


def _request(state: State) -> FeedbackRequest:
    check = state["check"]
    gaps = []
    for gap in check.gaps:
        if isinstance(check, Assessment):
            target = gap.question
            binding = state.get("binding")
            if binding and binding.status == "found":
                target = target.replace("{bridge}", binding.entity)
        else:
            target = gap.claim
        gaps.append((gap.kind, target, gap.quotes))
    return FeedbackRequest(state["trial"].item.question,
                           tuple(t.query for t in state["traces"]), tuple(gaps))


async def _feedback(state: State, runtime: Runtime[Execution]) -> dict:
    ctx, trial = runtime.context, state["trial"]
    if state.get("feedback") or len(state["traces"]) >= trial.hops:
        return _refuse(state, "FEEDBACK_EXHAUSTED")
    request = _request(state)
    tasks = JournalTasks(ctx.gateway, "feedback", state["parent"])
    result = await tasks.exchange(request)
    if ctx.gateway.failure or result.error:
        raise DataError(ctx.gateway.failure or result.error)
    query = result.content["query"]
    PlanRequest(query)
    key = fingerprint(query, trial.scope.identity, trial.arm)
    record = dict(stage=state["reviews"][-1]["stage"], query=query,
                  receipt=asdict(result.receipt), gaps=request.gaps, prior_mapping=state["packed"].mapping)
    ctx.gateway.journal.node("feedback", state["parent"], record)
    if any(key == fingerprint(q, trial.scope.identity, trial.arm) for q in request.visited):
        return dict(feedback=record, **_refuse(state, "DUPLICATE_QUERY"))
    decision = QueryDecision(query, "feedback", (record["stage"],), (), key, True)
    return dict(feedback=record, parent=digest([state["parent"], record]),
                decisions=[*state["decisions"], decision])


def _graph():
    graph = adaptive.retrieval_graph(State)
    graph.add_node("pack", _pack)
    graph.add_node("answer", _answer)
    graph.add_node("repair", _feedback)
    graph.add_node("supplement", adaptive._retrieve)
    graph.add_conditional_edges("pack", lambda s: END if s.get("refusal") else
                                "answer" if s["check"].status == "sufficient" else "repair")
    graph.add_conditional_edges("answer", lambda s: END if s["route"] == "direct"
                                or s["check"].status in ("supported", "no_answer") else "repair")
    graph.add_conditional_edges("repair", lambda s: END if s.get("refusal") else "supplement")
    graph.add_edge("supplement", "pack")
    return graph.compile()


_GRAPH = _graph()


async def run_e7(ctx: Execution) -> dict:
    journal = ctx.gateway.journal
    trial = journal.trial
    if trial.arm not in E7:
        raise DataError("INVALID_ARM")
    if journal.remaining() <= 0:
        raise DataError("DEADLINE")
    initial = State(trial=trial, traces=[], decisions=[], progress=[], reviews=[])
    with tracing_context(enabled=False):
        state = await _GRAPH.ainvoke(initial, context=ctx)
    result = adaptive.graph_result(state)
    status = "answered"
    if state.get("refusal"):
        status = "refused"
    elif state["reviews"] and state["check"].status == "no_answer":
        status = "no_answer"
    outcome = dict(status=status, refusal=state.get("refusal"), prediction=result["prediction"])
    if journal.batch.experiment is None:
        journal.node("outcome", ctx.root, outcome)
    result.update(outcome, initial_stop=state["stop"], feedback=state.get("feedback"),
                  reviews=state["reviews"])
    if result["route"] != "direct":
        result["planned"] += 1  # One shared opportunity, even after a single lookup.
    return result


async def run_feedback(batch: Batch, trial: Trial, resources: Resources,
                       transport: httpx.MockTransport) -> dict:
    """Run one synthetic E7 case. Technical failures propagate as DataError, never refusal."""
    if trial.arm not in E7 or batch.experiment is not None:
        raise DataError("INVALID_ARM")
    journal = Journal(batch, trial)
    gateway = Gateway(journal, transport, lambda _: None)
    root = digest([batch.binding, asdict(trial)])
    with ledger.exclusive(journal.lock):
        journal.recover()
        failed = journal.node("failure", root)
        if failed is not None:
            raise DataError(failed["reason"])
        resources.check(trial, gateway)
        try:
            with closing(ScopedBM25(resources.index)) as sparse:
                result = await run_e7(Execution(gateway, resources, root, sparse))
        except DataError as exc:
            if exc.code not in ("CACHE_BUSY", "FROZEN", "UNKNOWN_USAGE"):
                journal.node("failure", root, {"reason": exc.code})
            raise
        traces = result["traces"]
        work = usage(journal.records(), traces)
        limit = sum(E7[trial.arm])
        if len(traces) > trial.hops or work["candidates"] > 2 * limit or work["logical_pairs"] > limit:
            raise DataError("LOGICAL_BUDGET")
        return dict(result, work=work)
