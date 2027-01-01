"""Single-writer E4/E5 execution. Model inputs and scoring references never share a context."""
import json
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

import httpx

from deeprag.config import SETTINGS
from deeprag.data.contracts import DataError, canonical, digest, write_json
from deeprag.experiments.ledger import exclusive, read_json
from deeprag.generation import offline, qwen
from deeprag.generation.budget import usage_of
from deeprag.query import QueryContext, fingerprint, make_window, next_query
from deeprag.query.contracts import BindingResult, Plan, QueryDecision, Window

from .calls import Gateway, token_split
from .ledger import Batch, Journal, checkpoints, export_records
from .merge import merge
from .profile import ADAPTIVE, E5_V2, E6_V2, E7, Trial, configuration
from .retrieval import HopContext, HopTrace, Resources, ScopedBM25, retrieve_hop


@dataclass(frozen=True)
class Bundle:
    """Pass the trusted checksum separately when transferring to an offline reader."""
    data: dict
    checksum: str

    @classmethod
    def seal(cls, obj: dict) -> "Bundle":
        return cls(json.loads(canonical(obj)), digest(obj))

    @classmethod
    def load(cls, path: Path, checksum: str) -> "Bundle":
        value = cls(read_json(path), checksum)
        value.verify()
        return value

    def verify(self) -> None:
        if digest(self.data) != self.checksum:
            raise DataError("ARTIFACT_MISMATCH")

    def save(self, path: Path) -> None:
        self.verify()
        if path.exists() or path.is_symlink():
            raise DataError("PUBLICATION_CONFLICT")
        write_json(path, self.data)


@dataclass(frozen=True)
class Execution:
    gateway: Gateway
    resources: Resources
    root: str
    sparse: ScopedBM25


def original(trial: Trial) -> QueryDecision:
    q = trial.item.question
    return QueryDecision(q, "original", ("original",), (),
                         fingerprint(q, trial.scope.identity, trial.arm), True)


def delivery(trial: Trial, traces: list[HopTrace]) -> tuple[dict, offline.Packed]:
    if len(traces) > trial.hops:
        raise DataError("HOP_ORDER")
    fallback = (trial.arm in (*E5_V2, *E6_V2, *E7) and len(traces) >= 2
                and traces[1].decision.get("source") == "original"
                and traces[1].query == trial.item.question)
    ranking = merge(traces, original_fallback=fallback)
    leaders = tuple(t.reranked[0][0] for t in traces if t.reranked)

    def fits(request: offline.GenerationRequest) -> bool:
        return qwen.input_bound(qwen.build_request(request, SETTINGS)) <= SETTINGS.llm.max_input_tokens

    packed = offline.pack(trial.item, ranking.top(), fits=fits,
                          leaders=leaders if len(set(leaders)) > 1 else ())
    return dict(order=ranking.order, cumulative=ranking.cumulative,
                origins=ranking.origins, parents=ranking.parents), packed


def prediction(trial: Trial, packed: offline.Packed, response: dict | None) -> dict:
    if response is None:
        result = offline.GenerationResult("", "empty_context", qwen.VERSION)
    else:
        result = qwen._response(response, usage_of(response["usage"]))
    return asdict(offline.parse(trial.item.sample_id, result, packed.request.allowed))


async def bind_bridge(gateway: Gateway, context: QueryContext, trace: HopTrace,
                      previous: str) -> tuple[Window, BindingResult, str]:
    window = make_window(context, trace.top())
    dependency = digest([previous, window.identity])
    gateway.journal.begin("bridge", dependency)
    binding = await gateway.bind(context.plan, window, dependency)
    if gateway.failure:
        raise DataError(gateway.failure)
    gateway.journal.node("bridge", dependency, asdict(binding))
    return window, binding, digest([dependency, asdict(binding)])


def pack_traces(journal: Journal, traces: list[HopTrace], parent: str, *,
                after: bool = False) -> tuple[dict, offline.Packed]:
    suffix = "_after" if after else ""
    journal.begin("merge" + suffix, parent)
    ranking, packed = delivery(journal.trial, traces)
    journal.node("merge" + suffix, parent, ranking)
    journal.node("pack" + suffix, digest(ranking), asdict(packed))
    return ranking, packed


async def answer(gateway: Gateway, packed: offline.Packed, parent: str, *, after: bool = False) -> dict:
    journal = gateway.journal
    task = "answer_after" if after else "answer"
    trial = journal.trial
    payload = response = None
    if packed.mapping and trial.arm != "e5_raw":
        payload = qwen.build_request(packed.request, SETTINGS)
        journal.begin(task, digest([asdict(packed), payload]))
        response = await gateway.chat(task, digest([parent, asdict(packed)]), canonical(payload))
    pred = prediction(trial, packed, response)
    journal.node(task, digest([asdict(packed), payload]), pred)
    return dict(prediction=pred, answer_request=digest(payload), response=response)


async def run_two_hops(plan: Plan | None, ctx: Execution) -> dict:
    gateway = ctx.gateway
    journal = gateway.journal
    trial = journal.trial
    if trial.arm in ADAPTIVE or trial.arm in E7:
        raise DataError("INVALID_ARM")
    if trial.hops == 2:
        if (not plan or plan.question != trial.item.question
                or digest(journal.node("plan", ctx.root)) != plan.identity):
            raise DataError("UNAPPROVED_PLAN")
        previous = plan.identity
        context = QueryContext(plan, trial.scope.identity, trial.arm)
    elif plan is not None:
        raise DataError("UNEXPECTED_PLAN")
    else:
        previous = ctx.root

    binding, window = None, None
    traces, decisions = [], []
    for step in range(1, trial.hops + 1):
        decision = next_query(step, binding, context) if plan else original(trial)
        decisions.append(asdict(decision))
        journal.node(f"retrieve_{step}_decision", previous, asdict(decision))
        if decision.stop_reason:
            if plan and (not plan.receipt.settled or binding and binding.status == "fault"):
                raise DataError(decision.stop_reason)
            break
        trace = await retrieve_hop(decision, trial.scope,
                                   HopContext(gateway, ctx.resources, step, previous, ctx.sparse))
        traces.append(trace)
        previous = digest(asdict(trace))
        if step == 1 and plan:
            if plan.kind == "bridge" and not plan.error:
                # The first query must still be admissible when its window is created.
                window, binding, previous = await bind_bridge(gateway, context, trace, previous)
            context = replace(context, visited=(decision.query,), window=window)

    parent = digest([previous, decisions])
    ranking, packed = pack_traces(journal, traces, parent)
    output = await answer(gateway, packed, parent)
    return dict(trial=asdict(trial), plan=asdict(plan) if plan else None,
                planned=trial.hops, entered=len(traces), completed=len(traces),
                depth=plan.depth if plan else 1,
                executed_depth=2 if binding and binding.status == "found" and len(traces) == 2
                and decisions[1]["dependency_complete"] else min(len(traces), 1),
                plan_valid=plan.valid if plan else None, decisions=decisions,
                stop=decisions[-1]["stop_reason"], window=asdict(window) if window else None,
                binding=asdict(binding) if binding else None, traces=[asdict(t) for t in traces],
                ranking=ranking, packed=asdict(packed), **output)


def usage(rows: list, traces: list[dict]) -> dict:
    """Count historical consumption once at its source. Retries still consume dispatch and pair limits."""
    dispatched = [r for r in rows if r["state"] != "cached"]
    settled = [r for r in dispatched if r["state"] == "settled"]
    splits = [token_split(r["task"], r["receipt"]["output"]) for r in settled]
    inputs, outputs = sum(u[0] for u in splits), sum(u[1] for u in splits)
    return dict(candidates=sum(len(t["bm25"]) + len(t["dense"]) for t in traces),
                logical_pairs=sum(len(t["pool"]) for t in traces),
                channels=2 * len(traces),
                native_searches=sum(t["work"]["native"] for t in traces),
                cache_hits=len(rows) - len(dispatched),
                retries=sum(r["state"] == "retry" for r in dispatched),
                mock_attempts=len(dispatched), sent_requests=sum(
                    r["receipt"]["http"] is not None for r in dispatched),
                input_tokens=inputs, output_tokens=outputs, tokens=inputs + outputs,
                sent_pairs=sum(r["receipt"]["cost"]["pairs"] for r in dispatched),
                nominal_units=sum(r["receipt"]["cost"]["nominal"] for r in settled),
                real_calls=0, paid_cny=0)


def _finish(journal: Journal, result: dict, root: str) -> Bundle:
    with journal.tx() as state:
        rows = export_records(state, journal.key)
        steps = checkpoints(state, journal.key, journal.batch.binding)
    if any(r["state"] not in ("settled", "retry", "cached") for r in rows):
        raise DataError("INCOMPLETE_CALLS")
    work = usage(rows, result["traces"])
    limit = journal.trial.hops * journal.profile.strategy(journal.trial.arm).pool_size
    if work["candidates"] > 2 * limit or work["logical_pairs"] > limit:
        raise DataError("LOGICAL_BUDGET")
    return Bundle.seal(dict(result=result, root=root, run=journal.batch.run_id,
                            authority=journal.batch.binding, config=configuration(),
                            attempts=rows, checkpoints=steps, work=work))


def _verify_publication(journal: Journal, bundle: Bundle, state: dict) -> None:
    # All success paths, including a crash after result creation, use the same reader.
    from .replay import verify_run

    key = journal.key
    node = state["nodes"][key + "/result"]
    root = digest([journal.batch.binding, asdict(journal.trial)])
    verify_run(bundle)
    data = bundle.data
    if (node["parent"] != root or node["digest"] != bundle.checksum
            or data["root"] != root or data["run"] != journal.batch.run_id
            or data["authority"] != journal.batch.binding
            or digest(export_records(state, key)) != digest(data["attempts"])
            or checkpoints(state, key, journal.batch.binding) != data["checkpoints"]):
        raise DataError("SEAL_CONFLICT")


def _publish(journal: Journal, bundle: Bundle) -> None:
    with journal.tx(check_config=True) as state:
        _verify_publication(journal, bundle, state)
        if state["seals"].setdefault(journal.key, bundle.checksum) != bundle.checksum:
            raise DataError("SEAL_CONFLICT")


async def run(batch: Batch, trial: Trial, resources: Resources, transport: httpx.MockTransport,
              *, interrupt: Callable[[str], None] = lambda _: None) -> Bundle:
    if batch.experiment is not None or trial.arm in E7:
        raise DataError("MOCK_REQUIRED")
    journal = Journal(batch, trial)
    gateway = Gateway(journal, transport, interrupt)
    root = digest([batch.binding, asdict(trial)])
    with exclusive(journal.lock):
        journal.recover()
        with journal.tx() as state:
            sealed = state["seals"].get(trial.key)
        existing = journal.node("result", root)
        if existing is not None:
            bundle = Bundle.seal(existing)
            if sealed and sealed != bundle.checksum:
                raise DataError("SEAL_CONFLICT")
            _publish(journal, bundle)
            return bundle
        if sealed:
            raise DataError("MISSING_TERMINAL")
        failed = journal.node("failure", root)
        if failed is not None:
            raise DataError(failed["reason"])
        resources.check(trial, gateway)
        try:
            plan = None
            if trial.hops == 2:
                journal.begin("plan", root)
                plan = await gateway.plan(root)
                if gateway.failure:
                    raise DataError(gateway.failure)
                journal.node("plan", root, asdict(plan))
                if not plan.receipt.settled:
                    raise DataError(plan.receipt.fault or "UNSETTLED")
            with closing(ScopedBM25(resources.index)) as sparse:
                result = await run_two_hops(plan, Execution(gateway, resources, root, sparse))
            bundle = _finish(journal, result, root)
            journal.node("result", root, bundle.data)
            interrupt("before_seal")
            _publish(journal, bundle)
            return bundle
        except DataError as exc:
            if exc.code not in ("CACHE_BUSY", "FROZEN", "UNKNOWN_USAGE"):
                journal.node("failure", root, {"reason": exc.code})
            raise


async def resume(batch: Batch, trial: Trial, resources: Resources,
                 transport: httpx.MockTransport) -> Bundle:
    return await run(batch, trial, resources, transport)


def collect(batch: Batch, trials: list[Trial]) -> tuple[Bundle, ...]:
    """Publish only a complete frozen cohort. No dispatch, partial denominator or reordering."""
    order = batch.order(trials)
    members = {trial.key: trial for trial in trials}
    with batch.transaction(trials[0], check_config=True) as state:
        if set(state["seals"]) != set(order):
            raise DataError("INCOMPLETE_BATCH")
        results = []
        for key in order:
            node = state["nodes"].get(key + "/result")
            if not node or node["digest"] != state["seals"][key]:
                raise DataError("SEAL_CONFLICT")
            value = Bundle(node["output"], node["digest"])
            _verify_publication(Journal(batch, members[key]), value, state)
            results.append(value)
        return tuple(results)
