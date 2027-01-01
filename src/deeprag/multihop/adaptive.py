"""E6: a bounded retrieval graph. Only the runner owns resources and service access."""
import re
from dataclasses import asdict, replace
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langsmith import tracing_context

from deeprag.data.contracts import DataError, digest
from deeprag.generation.offline import Packed, Prediction
from deeprag.query import BindingResult, Plan, QueryContext, QueryDecision, Window, next_query
from deeprag.query.constraints import contains, normalize, safe
from deeprag.retrieval.bm25 import tokenize

from .profile import ADAPTIVE, E6_V2, E7, Trial
from .retrieval import HopContext, HopTrace, retrieve_hop
from .runner import Execution, answer, bind_bridge, delivery, original, pack_traces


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


# Only admit a single named subject and a short, flat attribute question.
_NAME = r"[A-Z][\w-]*(?: [A-Z][\w-]*)*"
_LOOKUP = re.compile(
    rf"(?:(?:Who|What|Where|When|How [a-z]+) (?:is|was) (?:the [a-z-]+ of )?{_NAME}"
    rf"|Who [a-z]+ {_NAME}"
    rf"|(?:What|When|Where|How(?: [a-z]+){{0,2}}) (?:do|does|did) {_NAME} [a-z]+"
    rf"|(?:What|When|Where) (?:is|was) {_NAME}(?:['’]s)? [a-z-]+"
    rf"|{_NAME} (?:is|was) (?:what|which)(?: [a-z-]+)+)\?"
)
_FUNCTION_WORDS = frozenset("a an the of for on in at by to is are was were s who what which "
                            "when where how did does do".split())


def _single_lookup(question: str) -> bool:
    text = " ".join(question.split())
    return bool(len(text.split()) <= 12 and _LOOKUP.fullmatch(text) and not re.search(
        r"\b(and|or|both|than|that|whose|with|between)\b", text, re.I))


def _covered(trial: Trial, trace: HopTrace, targets: list[tuple[str, str]],
             binding: BindingResult | None = None) -> tuple[str, ...]:
    """Conservative lexical check over the exact sentences that would reach the answer."""
    _, packed = delivery(trial, [trace])
    if binding:
        visible = {(r["document_id"], r["sent_id"]) for r in packed.mapping.values()}
        if any((s.document_id, s.sent_id) not in visible for s in binding.sources):
            return ()
    chunks = {c.chunk_id: c for c in trace.top()}
    seen = []
    for name, query in targets:
        subject = normalize(name)
        asked = set(tokenize(normalize(query)))
        terms = asked - set(tokenize(subject)) - _FUNCTION_WORDS
        if not any(t.isalpha() for t in terms):
            continue
        for ref in packed.mapping.values():
            if normalize(ref["title"]) != subject:
                continue
            chunk = chunks[ref["chunk_id"]]
            text = chunk.sentences[chunk.sentence_ids.index(ref["sent_id"])]
            if not safe(text) or not contains(normalize(text), subject):
                continue
            words = set(tokenize(normalize(text)))
            if (terms <= words and words - asked - _FUNCTION_WORDS
                    and not words.intersection({"not", "never", "unknown"})):
                seen.append(name)
                break
    return tuple(seen)


async def _route(state: State, runtime: Runtime[Execution]) -> dict:
    trial, ctx = state["trial"], runtime.context
    # Only this explicit self-contained operation is admitted on the independent set.
    if (trial.scope.protocol == "Mixed" and trial.item.question.startswith("Uppercase: ")
            and trial.item.question.removeprefix("Uppercase: ").strip()):
        return dict(route="direct", route_reason="INPUT_TRANSFORM", pending=(), stop="DIRECT")

    if trial.arm in (*E6_V2, *E7) and _single_lookup(trial.item.question):
        return dict(route="single", route_reason="SINGLE_LOOKUP", pending=(1,),
                    parent=ctx.root, decisions=[original(trial)])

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
    trial, traces = state["trial"], state["traces"]
    v2 = trial.arm in (*E6_V2, *E7)
    step, last = len(traces), traces[-1]
    pending = state["pending"]
    seen = state["progress"][-1]["seen"] if state["progress"] else ()
    updates = {}

    def record(reason: str, *, stop: str = "") -> dict:
        event = dict(hop=step, seen=seen, pending=pending, reason=reason)
        return dict(updates, pending=pending, progress=[*state["progress"], event], stop=stop)

    if step >= min(2, trial.hops):
        # The last independent or filled query has run. No further extraction or dispatch.
        pending = ()
        return record("SECOND_QUERY_EXECUTED", stop="ROUND_LIMIT")
    if not last.reranked:
        return record("EMPTY_RANKING", stop="NO_PROGRESS")
    if state["route"] == "single":
        pending = ()
        failed = state.get("plan") and state["plan"].error
        return record("ORIGINAL_EXECUTED", stop="PLAN_FAILED" if failed else "PLAN_COMPLETE")

    plan = state["plan"]
    context = QueryContext(plan, trial.scope.identity, trial.arm)
    binding = window = None
    if plan.kind == "comparison":
        reason = "SECOND_SUBJECT_MISSING"
        if not v2:
            _, preview = delivery(trial, traces)
            titles = {normalize(row["title"]) for row in preview.mapping.values()}
            seen = tuple(name for name in plan.subjects if normalize(name) in titles)
            pending = tuple(i for i in pending if plan.subjects[i - 1] not in seen)
            if not pending:
                return record("BOTH_SUBJECTS_VISIBLE", stop="PLAN_COMPLETE")
            if 1 in pending:
                return record("FIRST_SUBJECT_MISSING", stop="NO_PROGRESS")
    else:
        window, binding, parent = await bind_bridge(runtime.context.gateway, context, last,
                                                    state["parent"])
        updates.update(window=window, binding=binding, parent=parent)
        if binding.status == "fault" or (binding.receipt and not binding.receipt.settled):
            raise DataError(binding.reason)
        if binding.status != "found" and not v2:
            return record(binding.reason, stop="NO_PROGRESS")
        if binding.status == "found":
            seen = (binding.entity,)
            pending = (2,)
            if not v2 and any(normalize(s.title) == normalize(binding.entity) for s in window.sources):
                pending = ()
                return record("TARGET_TITLE_VISIBLE", stop="PLAN_COMPLETE")
        reason = "GROUNDED_BRIDGE"

    context = replace(context, visited=(last.query,), window=window)
    candidate = next_query(2, binding, context)
    if candidate.stop_reason:
        updates["decisions"] = [*state["decisions"], candidate]
        return record(candidate.stop_reason, stop=candidate.stop_reason)
    if candidate.source == "original" or not candidate.dependency_complete:
        if not (v2 and binding and candidate.source == "original"):
            return record("NO_VALID_SUBQUESTION", stop="NO_PROGRESS")
        reason = "BRIDGE_FALLBACK"
    elif v2:
        if binding:
            if _covered(trial, last, [(binding.entity, candidate.query)], binding):
                pending = ()
                return record("TARGET_ATTRIBUTE_VISIBLE", stop="PLAN_COMPLETE")
        else:
            targets = [(plan.subjects[0], last.query), (plan.subjects[1], candidate.query)]
            seen = _covered(trial, last, targets)
            pending = tuple(i for i in pending if plan.subjects[i - 1] not in seen)
            if not pending:
                return record("BOTH_ATTRIBUTES_VISIBLE", stop="PLAN_COMPLETE")
            reason = "COMPARISON_INCOMPLETE"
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


def retrieval_graph(schema):
    """Share only the original route and at most two planned retrievals."""
    graph = StateGraph(schema, context_schema=Execution)
    graph.add_node("route", _route)
    graph.add_node("retrieve", _retrieve)
    graph.add_node("advance", _advance)
    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", lambda s: s["route"],
                                {"direct": "answer", "single": "retrieve", "multi": "retrieve"})
    graph.add_edge("retrieve", "advance")
    graph.add_conditional_edges("advance", lambda s: bool(s["stop"]), {True: "pack", False: "retrieve"})
    return graph


def _graph():
    graph = retrieval_graph(State)
    graph.add_node("pack", _pack)
    graph.add_node("answer", _answer)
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
    return graph_result(state)


def graph_result(state: State) -> dict:
    trial = state["trial"]
    plan, binding, window = state.get("plan"), state.get("binding"), state.get("window")
    traces, packed = state["traces"], state.get("packed")
    rounds = len(traces)
    return dict(trial=asdict(trial), route=state["route"], route_reason=state["route_reason"],
                planned={"direct": 0, "single": 1, "multi": 2}[state["route"]],
                entered=rounds, completed=rounds, progress=state["progress"], stop=state["stop"],
                plan=asdict(plan) if plan else None, plan_valid=plan.valid if plan else None,
                depth=plan.depth if plan else min(rounds, 1),
                executed_depth=2 if binding and rounds >= 2 and state["decisions"][1].dependency_complete
                and traces[1].decision["source"] != "feedback"
                else min(rounds, 1),
                window=asdict(window) if window else None, binding=asdict(binding) if binding else None,
                decisions=[asdict(d) for d in state["decisions"]], traces=[asdict(t) for t in traces],
                ranking=state.get("ranking"), packed=asdict(packed) if packed else None, **state["output"])
