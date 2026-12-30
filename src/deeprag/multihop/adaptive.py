"""E6: a bounded retrieval graph. Only the runner owns resources and service access."""
from dataclasses import asdict, replace
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langsmith import tracing_context

from deeprag.data.contracts import DataError, digest
from deeprag.generation.offline import Packed, Prediction
from deeprag.query import BindingResult, Plan, QueryContext, QueryDecision, Window, next_query
from deeprag.query.constraints import normalize

from .profile import ADAPTIVE, Trial
from .retrieval import HopContext, HopTrace, retrieve_hop
from .runner import Execution, answer, bind_bridge, delivery, pack_traces


class State(TypedDict, total=False):
    trial: Trial
    route: str
    route_reason: str
    plan: Plan
    pending: tuple[int, ...]
    decisions: list[QueryDecision]
    traces: list[HopTrace]
    parent: str
    window: Window
    binding: BindingResult
    progress: list[dict]
    stop: str
    ranking: dict
    packed: Packed
    output: dict


async def _route(state: State, runtime: Runtime[Execution]) -> dict:
    trial, ctx = state["trial"], runtime.context
    # Only this explicit self-contained operation is admitted on the independent set.
    if (trial.scope.protocol == "Mixed" and trial.item.question.startswith("Uppercase: ")
            and trial.item.question.removeprefix("Uppercase: ").strip()):
        return dict(route="direct", route_reason="INPUT_TRANSFORM", pending=(), stop="DIRECT")

    journal = ctx.gateway.journal
    journal.begin("plan", ctx.root)
    plan = await ctx.gateway.plan(ctx.root)
    if ctx.gateway.failure or not plan.receipt.settled:
        raise DataError(ctx.gateway.failure or plan.receipt.fault or "UNSETTLED")
    journal.node("plan", ctx.root, asdict(plan))
    first = next_query(1, None, QueryContext(plan, trial.scope.identity, trial.arm))
    if first.stop_reason:
        raise DataError(first.stop_reason)
    if first.source == "original":
        reason = plan.error or ("SINGLE_TARGET" if plan.kind == "simple" else "FIRST_QUERY_FALLBACK")
        return dict(route="single", route_reason=reason, pending=(1,), plan=plan,
                    parent=plan.identity, decisions=[first])
    reason = "DEPENDENT_SLOT" if plan.kind == "bridge" else "TWO_SUBJECTS"
    return dict(route="multi", route_reason=reason, pending=(1, 2), plan=plan,
                parent=plan.identity, decisions=[first])


async def _retrieve(state: State, runtime: Runtime[Execution]) -> dict:
    ctx, trial = runtime.context, state["trial"]
    step = len(state["traces"]) + 1
    query = state["decisions"][-1]
    parent = state["parent"]
    ctx.gateway.journal.node(f"retrieve_{step}_decision", parent, asdict(query))
    trace = await retrieve_hop(query, trial.scope,
                               HopContext(ctx.gateway, ctx.resources, step, parent, ctx.sparse))
    return dict(traces=[*state["traces"], trace], parent=digest(asdict(trace)))


async def _advance(state: State, runtime: Runtime[Execution]) -> dict:
    """Only observable retrieval progress can release a second query."""
    plan, trial, traces = state["plan"], state["trial"], state["traces"]
    step, last = len(traces), traces[-1]
    pending = state["pending"]
    seen = state["progress"][-1]["seen"] if state["progress"] else ()
    updates = {}

    def record(reason: str, *, stop: str = "") -> dict:
        event = dict(hop=step, seen=seen, pending=pending, reason=reason)
        return dict(updates, pending=pending, progress=[*state["progress"], event], stop=stop)

    if step >= trial.hops:
        # The last independent or filled query has run. No further extraction or dispatch.
        pending = ()
        return record("SECOND_QUERY_EXECUTED", stop="ROUND_LIMIT")
    if not last.reranked:
        return record("EMPTY_RANKING", stop="NO_PROGRESS")
    if state["route"] == "single":
        pending = ()
        return record("ORIGINAL_EXECUTED", stop="PLAN_FAILED" if plan.error else "PLAN_COMPLETE")

    context = QueryContext(plan, trial.scope.identity, trial.arm)
    binding = window = None
    if plan.kind == "comparison":
        # Check the first answer-sized projection, never the unexposed tail of the pool.
        _, preview = delivery(trial, traces)
        titles = {normalize(row["title"]) for row in preview.mapping.values()}
        seen = tuple(name for name in plan.subjects if normalize(name) in titles)
        pending = tuple(i for i in pending if plan.subjects[i - 1] not in seen)
        if not pending:
            return record("BOTH_SUBJECTS_VISIBLE", stop="PLAN_COMPLETE")
        if 1 in pending:
            return record("FIRST_SUBJECT_MISSING", stop="NO_PROGRESS")
        reason = "SECOND_SUBJECT_MISSING"
    else:
        window, binding, parent = await bind_bridge(runtime.context.gateway, context, last,
                                                    state["parent"])
        updates.update(window=window, binding=binding, parent=parent)
        if binding.status == "fault" or (binding.receipt and not binding.receipt.settled):
            raise DataError(binding.reason)
        if binding.status != "found":
            return record(binding.reason, stop="NO_PROGRESS")
        seen = (binding.entity,)
        pending = (2,)
        # A mention alone cannot stand in for reaching the target document.
        if any(normalize(s.title) == normalize(binding.entity) for s in window.sources):
            pending = ()
            return record("TARGET_TITLE_VISIBLE", stop="PLAN_COMPLETE")
        reason = "GROUNDED_BRIDGE"

    context = replace(context, visited=(last.query,), window=window)
    candidate = next_query(2, binding, context)
    if candidate.stop_reason:
        updates["decisions"] = [*state["decisions"], candidate]
        return record(candidate.stop_reason, stop=candidate.stop_reason)
    if candidate.source == "original" or not candidate.dependency_complete:
        return record("NO_VALID_SUBQUESTION", stop="NO_PROGRESS")
    updates["decisions"] = [*state["decisions"], candidate]
    return record(reason)


def _pack(state: State, runtime: Runtime[Execution]) -> dict:
    parent = digest([state["parent"], [asdict(d) for d in state["decisions"]]])
    ranking, packed = pack_traces(runtime.context.gateway.journal, state["traces"], parent)
    return dict(parent=parent, ranking=ranking, packed=packed)


async def _answer(state: State, runtime: Runtime[Execution]) -> dict:
    if state["route"] == "direct":
        item = state["trial"].item
        text = item.question.removeprefix("Uppercase: ").upper()
        return dict(output=dict(prediction=asdict(Prediction(item.sample_id, "mock", text, [], None)),
                                answer_request=None, response=None))
    return dict(output=await answer(runtime.context.gateway, state["packed"], state["parent"]))


def _graph():
    graph = StateGraph(State, context_schema=Execution)
    graph.add_node("route", _route)
    graph.add_node("retrieve", _retrieve)
    graph.add_node("advance", _advance)
    graph.add_node("pack", _pack)
    graph.add_node("answer", _answer)
    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", lambda s: s["route"],
                                {"direct": "answer", "single": "retrieve", "multi": "retrieve"})
    graph.add_edge("retrieve", "advance")
    graph.add_conditional_edges("advance", lambda s: bool(s["stop"]), {True: "pack", False: "retrieve"})
    graph.add_edge("pack", "answer")
    graph.add_edge("answer", END)
    return graph.compile()


_GRAPH = _graph()


async def run_adaptive(ctx: Execution) -> dict:
    journal = ctx.gateway.journal
    trial = journal.trial
    if trial.arm not in ADAPTIVE:
        raise DataError("INVALID_ARM")
    if journal.remaining() <= 0:
        raise DataError("DEADLINE")
    initial = State(trial=trial, progress=[], traces=[], decisions=[])
    # Never export questions, graph state or service results to an external tracer.
    with tracing_context(enabled=False):
        state = await _GRAPH.ainvoke(initial, {"recursion_limit": 10}, context=ctx)
    plan, binding, window = state.get("plan"), state.get("binding"), state.get("window")
    traces, packed = state["traces"], state.get("packed")
    rounds = len(traces)
    return dict(trial=asdict(trial), route=state["route"], route_reason=state["route_reason"],
                planned={"direct": 0, "single": 1, "multi": 2}[state["route"]],
                entered=rounds, completed=rounds, progress=state["progress"], stop=state["stop"],
                plan=asdict(plan) if plan else None, plan_valid=plan.valid if plan else None,
                depth=plan.depth if plan else 0,
                executed_depth=2 if binding and rounds == 2 else min(rounds, 1),
                window=asdict(window) if window else None, binding=asdict(binding) if binding else None,
                decisions=[asdict(d) for d in state["decisions"]], traces=[asdict(t) for t in traces],
                ranking=state.get("ranking"), packed=asdict(packed) if packed else None, **state["output"])
