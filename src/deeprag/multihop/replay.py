"""Sealed-artifact reader. Never builds a transport, channel, vector index or run ledger."""
from dataclasses import asdict, replace
from pathlib import Path

from deeprag.data.contracts import DataError, canonical, digest
from deeprag.evaluation import hotpot
from deeprag.evaluation.evidence import mapped_keys, sentence_map, support_keys
from deeprag.evaluation.paired import _covered
from deeprag.generation import offline, qwen
from deeprag.config import CONFIGS, SETTINGS
from deeprag.generation.budget import usage_of
from deeprag.query import QueryContext, make_window, next_query
from deeprag.query.bridge import bridge_request, resolve
from deeprag.query.contracts import BindingResult, Plan, Receipt
from deeprag.query.planning import _compile
from deeprag.query.tasks import BridgeRequest, PlanRequest, _parse, _profiles, prepare
from deeprag.retrieval import embedding, rerank
from deeprag.retrieval.chunks import Chunk, valid_id
from deeprag.retrieval.dense import candidate_limits, sha

from .calls import chat_limit, check_charge
from .ledger import Cap, check_history
from .profile import ARMS, SERVICES, Scope, Trial, configuration
from .retrieval import HopTrace, restore_hits
from .runner import Bundle, delivery, original, prediction, usage


def _verify_cache(row: dict, trial: Trial, authority: str) -> None:
    """Portable donor binding. A cached consumer has no dispatch or charge of its own."""
    donor, origin, receipt = row["from"], row["origin"], row["receipt"]
    parts = donor.split("/")
    own = row["op"].split("/")
    expected = digest([donor, row["request"], origin["parent"], origin["reserved"],
                       row["cache"], authority])
    if (row["task"] not in ("embed", "rerank") or trial.scope.protocol != "Pooled"
            or len(parts) != 7 or parts[:2] != own[:2] or parts[3] != trial.arm
            or not valid_id(parts[2]) or parts[2] == own[2] or parts[5:] != own[5:]
            or parts[4] not in [f"retrieve_{n + 1}" for n in range(trial.hops)]
            or row["attempt"] != 1 or receipt["binding"] != expected
            or type(origin["attempt"]) is not int or type(receipt["attempt"]) is not int
            or origin["attempt"] != receipt["attempt"] or origin["attempt"] not in (1, 2)
            or origin["reserved"] != row["reserved"] or origin["settled"] > row["started"]
            or receipt["outcome"] != "settled" or digest(row["cost"]) != digest(asdict(Cap(0, 0, 0, 0)))
            or {"sent", "received", "settled", "cooldown"} & row.keys()):
        raise DataError("CACHE_DRIFT")


def _attempts(data: dict, trial: Trial) -> dict:
    groups = {}
    for row in data["attempts"]:
        task = row["task"]
        step = row["op"].split("/")[-3]
        op = "/".join((data["run"], trial.key, step, SERVICES[task], task))
        if (row["op"] != op or row["trial"] != trial.key or row["arm"] != trial.arm
                or row["service"] != SERVICES[task] or row["state"] not in ("settled", "cached", "retry")
                or not isinstance(row.get("receipt"), dict)
                or digest(row["receipt"]) != row.get("receipt_digest")):
            raise DataError("RECEIPT_DRIFT")
        groups.setdefault((step, task), []).append(row)
    calls = {}
    for key, history in groups.items():
        check_history(history[0]["op"], history, data["authority"])
        if (len(history) > 1 + data["config"]["profile"]["max_retries"]
                or history[-1]["state"] == "retry"):
            raise DataError("RETRY_DRIFT")
        for row in history:
            if row["state"] == "cached":
                _verify_cache(row, trial, data["authority"])
            elif ("from" in row or "origin" in row
                  or not 0 < row["started"] <= row["sent"] <= row["received"] <= row["settled"]
                  or row["attempt"] == 2 and (row["started"] < history[0]["settled"]
                                               or row["sent"] < history[0]["cooldown"])):
                raise DataError("DISPATCH_DRIFT")
            check_charge(row)
        calls[key] = history
    return calls


def _verify_calls(data: dict, trial: Trial, traces: list[HopTrace], body: dict | None) -> None:
    saved = data["result"]
    root = digest([data["authority"], asdict(trial)])
    if data["root"] != root:
        raise DataError("WRONG_RUN")
    calls = _attempts(data, trial)
    # A portable cache hit adds the donor receipt to the consumer's local row.
    operations = {}
    for history in calls.values():
        row = history[-1]
        if row["state"] == "cached":
            history = [{k: v for k, v in row.items()
                        if k not in ("receipt", "receipt_digest", "origin")}]
        operations[row["op"]] = digest(history)
    stamps = {"operations": operations}
    last = 0

    def checkpoint(name: str, parent: str, value: object) -> None:
        stamps[name] = [parent, digest(value)]

    def consume(step: str, task: str, payload: bytes, parent: str,
                cache: str | None = None, pairs: int = 0) -> dict:
        nonlocal last
        history = calls.pop((step, task), None)
        if not history:
            raise DataError("CALL_MISMATCH")
        row = history[-1]
        if (row["request"], row["parent"], row["cache"]) != (sha(payload), parent, cache):
            raise DataError("CALL_MISMATCH")
        if history[0]["started"] < last:
            raise DataError("DISPATCH_ORDER")
        last = row.get("settled", row["started"])
        cap = Cap(**row["reserved"])
        reply = row["receipt"]["output"]
        if cap.requests != 1 or cap.pairs != pairs:
            raise DataError("RESERVATION_DRIFT")
        if cache is not None:
            if cap.nominal or not 0 < cap.tokens <= (512 * pairs if pairs else 149):
                raise DataError("RESERVATION_DRIFT")
        else:
            limit, bound, output = chat_limit(task, payload)
            used = usage_of(reply["usage"])
            if cap != limit or not 0 < used.prompt <= bound or not 0 < used.completion <= output + 10:
                raise DataError("USAGE_DRIFT")
        return reply

    def proposal(
        task: str, parent: str, request: PlanRequest | BridgeRequest,
    ) -> tuple[Receipt, dict | None, str | None]:
        payload, identity, limits, schema = prepare(request, _profiles(CONFIGS), SETTINGS.llm)
        reply = consume(task, task, payload, parent)
        receipt = Receipt(*identity, usage_of(reply["usage"]))
        field = "plan" if task == "plan" else "binding"
        if (receipt.bound > limits.max_input_tokens or
                digest(asdict(receipt)) != digest(saved[field]["receipt"])):
            raise DataError("PROPOSAL_DRIFT")
        message = qwen._response(reply, receipt.usage)
        if message.finish_reason == "refusal":
            raise DataError("UNSETTLED")
        if message.finish_reason != "stop":
            return receipt, None, "INCOMPLETE_OUTPUT"
        try:
            return receipt, _parse(message.text, schema), None
        except DataError as error:
            return receipt, None, error.code

    previous = root
    plan = binding = window = None
    if trial.hops == 2:
        receipt, content, error = proposal("plan", root, PlanRequest(trial.item.question))
        try:
            plan = (Plan(trial.item.question, receipt, error=error) if error else
                    _compile(trial.item.question, receipt, content))
        except DataError as exc:
            plan = Plan(trial.item.question, receipt, error=exc.code)
        if plan.identity != digest(saved["plan"]):
            raise DataError("PLAN_DRIFT")
        checkpoint("plan", root, asdict(plan))
        previous = plan.identity
        context = QueryContext(plan, trial.scope.identity, trial.arm)
    for i in range(trial.hops):
        decision = next_query(i + 1, binding, context) if plan else original(trial)
        if (digest(asdict(decision)) != digest(saved["decisions"][i])
                or bool(decision.stop_reason) != (i >= len(traces))):
            raise DataError("DECISION_DRIFT")
        checkpoint(f"retrieve_{i + 1}_decision", previous, asdict(decision))
        if decision.stop_reason:
            break
        trace, step = traces[i], f"retrieve_{i + 1}"
        vector = trace.vector
        parent = digest([previous, asdict(decision), vector["key"]])
        payload = embedding.payload([trace.query])
        raw = consume(step, "embed", payload, parent, vector["key"])
        if (parent != trace.parent or vector["payload"] != sha(payload) or vector["position"] != 0
                or sha(embedding.parse(raw, 1)) != vector["sha256"]):
            raise DataError("VECTOR_DRIFT")
        if trace.pool:
            dependency = digest([digest([parent, vector]), trace.pool_key, trace.bm25, trace.dense])
            catalog = {k: Chunk.parse(v) for k, v in trace.chunks.items()}
            pool = restore_hits(trace.pool, catalog, trace.scope, "pool")
            output = consume(step, "rerank", rerank.request_body(trace.query, pool),
                             dependency, trace.pool_key, len(pool))
            if rerank.parse(output, len(pool)) != [dict(trace.reranked)[k] for k, _ in trace.pool]:
                raise DataError("RERANK_DRIFT")
        lanes = {k: v for k, v in trace.work.items() if k not in ("pairs", "candidates")}
        checkpoint(step + "_lanes", digest([parent, vector]),
                   dict(bm25=trace.bm25, dense=trace.dense, work=lanes, pool=trace.pool_key))
        checkpoint(step, parent, asdict(trace))
        previous = digest(asdict(trace))
        if plan and i == 0:
            if plan.kind == "bridge" and not plan.error:
                window = make_window(context, trace.top())
                dependency = digest([previous, window.identity])
                if window.sources:
                    receipt, content, error = proposal(
                        "bridge", dependency, bridge_request(plan, window))
                    binding = (BindingResult(window.identity, "missing", error, receipt) if error
                               else resolve(plan, window, receipt, content))
                else:
                    binding = BindingResult(window.identity, "missing", "EMPTY_WINDOW")
                if (digest(asdict(binding)) != digest(saved["binding"])
                        or digest(asdict(window)) != digest(saved["window"])):
                    raise DataError("BINDING_DRIFT")
                checkpoint("bridge", dependency, asdict(binding))
                previous = digest([dependency, asdict(binding)])
            context = replace(context, visited=(trace.query,), window=window)
    if saved["packed"]["mapping"]:
        parent = digest([digest([previous, saved["decisions"]]), saved["packed"]])
        if consume("answer", "answer", canonical(body), parent) != saved["response"]:
            raise DataError("ANSWER_DRIFT")
    elif saved["response"] is not None:
        raise DataError("UNBOUND_ANSWER")
    if calls:
        raise DataError("UNBOUND_CALL")
    if (digest(saved["binding"]) != digest(asdict(binding) if binding else None)
            or digest(saved["window"]) != digest(asdict(window) if window else None)):
        raise DataError("BINDING_DRIFT")
    if plan is None and saved["plan"] is not None:
        raise DataError("UNEXPECTED_PLAN")
    dependent = (binding is not None and binding.status == "found" and len(traces) == 2
                 and decision.dependency_complete)
    control = dict(planned=trial.hops, entered=len(traces), completed=len(traces),
                   depth=plan.depth if plan else 1, executed_depth=2 if dependent else 1,
                   plan_valid=plan.valid if plan else None, stop=decision.stop_reason)
    if digest(control) != digest({name: saved[name] for name in control}):
        raise DataError("CONTROL_DRIFT")
    checkpoint("merge", digest([previous, saved["decisions"]]), saved["ranking"])
    checkpoint("pack", digest(saved["ranking"]), saved["packed"])
    checkpoint("answer", digest([saved["packed"], body]), saved["prediction"])
    if stamps != data["checkpoints"]:
        raise DataError("CHECKPOINT_DRIFT")


def verify_run(bundle: Bundle) -> tuple[dict, dict]:
    """Single fail-closed boundary for scoring, replay, recovery and publication."""
    try:
        return _rebuild(bundle)
    except (KeyError, TypeError, IndexError, ValueError, AttributeError, OverflowError,
            RecursionError, StopIteration) as exc:
        raise DataError("INVALID_RUN_RECORD") from exc


def _rebuild(bundle: Bundle) -> tuple[dict, dict]:
    bundle.verify()
    data = bundle.data
    if digest(data["config"]) != digest(configuration()):
        raise DataError("VERSION_DRIFT")
    saved = data["result"]
    spec = saved["trial"]
    trial = Trial(offline.QuestionInput(**spec["item"]), Scope(**spec["scope"]),
                  spec["arm"], spec["index"], spec["backend"], spec["meter"])
    traces = [HopTrace(**row) for row in saved["traces"]]
    if (trial.meter not in ("synthetic", "pinned") or trial.backend not in ("lite", "exact")
            or trial.arm not in ARMS or trial.scope.split not in ("Smoke", "Development")
            or trial.scope.protocol not in ("Distractor", "Pooled")
            or not valid_id(trial.item.sample_id) or not valid_id(trial.index)
            or trial.scope.owner != (trial.item.sample_id if trial.scope.protocol == "Distractor"
                                     else "shared")):
        raise DataError("WRONG_SCOPE")
    if (not traces or len(traces) > trial.hops or len(traces) != saved["completed"]
            or len(saved["decisions"]) != trial.hops
            or any(t.scope != trial.scope.identity or t.versions["dense"] != trial.index
                   or t.depth != data["config"]["profile"][trial.arm]
                   or t.decision != saved["decisions"][i] for i, t in enumerate(traces))):
        raise DataError("TRACE_DRIFT")
    config = data["config"]
    for trace in traces:
        namespace = digest([config["profile"]["version"], config["space"], trial.arm, trial.meter,
                            trace.depth, trial.scope.identity, trial.index, "verbatim-v1"])
        if (trace.versions["namespace"] != namespace or trace.versions["space"] != config["space"]
                or trace.versions["depth"] != trace.depth
                or trace.versions["scorer"] != config["profile"]["rerank_revision"]):
            raise DataError("TRACE_VERSION_DRIFT")
        work = trace.work
        size = work["bm25_scope"]
        if any(type(v) is not int or v < 0 for v in work.values()):
            raise DataError("INVALID_WORK")
        counts = (enumerate(candidate_limits(size, trace.depth), 1)
                  if trial.backend == "lite" and size else [(0, size)])
        if ((work["native"], work["exact_scanned"]) not in counts or work["lanes"] != 2
                or len(trace.dense) != min(size, trace.depth)
                or len(trace.chunks) > work["bm25_scope"]):
            raise DataError("INVALID_WORK")
    ranking, packed = delivery(trial, traces)
    body = qwen.build_request(packed.request, SETTINGS) if packed.mapping else None
    _verify_calls(data, trial, traces, body)
    pred = prediction(trial, packed, saved["response"])
    work = usage(data["attempts"], saved["traces"])
    if (digest(ranking) != digest(saved["ranking"]) or digest(asdict(packed)) != digest(saved["packed"])
            or digest(body) != saved["answer_request"] or digest(pred) != digest(saved["prediction"])
            or digest(work) != digest(data["work"])):
        raise DataError("REPLAY_DRIFT")
    catalog = {k: Chunk.parse(row) for t in traces for k, row in t.chunks.items()}
    return saved, catalog


def _evidence(saved: dict, catalog: dict, reference: dict) -> dict:
    targets = support_keys(reference, sentence_map(catalog.values()))

    def found(keys) -> set:
        return targets & _covered(catalog, keys)

    seen, gains = set(), []
    for t in saved["traces"]:
        current = found(k for k, _ in t["reranked"])
        gains.append({"added": len(current - seen), "repeated": len(current & seen)})
        seen.update(current)
    visible = targets & mapped_keys(saved["packed"]["mapping"], catalog)
    top = found(saved["ranking"]["order"][:10])
    if not visible <= top <= seen or sum(g["added"] for g in gains) != len(seen):
        raise DataError("EVIDENCE_CONSERVATION")
    return dict(hops=gains, targets=len(targets), cumulative=len(seen), top10=len(top),
                visible=len(visible))


def _evaluate(bundle: Bundle, reference: dict) -> dict:
    saved, catalog = verify_run(bundle)
    sample = saved["trial"]["item"]["sample_id"]
    if reference["sample_id"] != sample:
        raise DataError("WRONG_SAMPLE")
    official, gold, citations = hotpot.export(
        [reference], [saved["prediction"]], {sample: saved["packed"]["mapping"]}, {sample: catalog})
    return dict(official=official, gold=gold, citations=citations,
                diagnostics=hotpot.diagnose(official, gold), evidence=_evidence(saved, catalog, reference))


def score(bundle: Bundle, reference: dict, scorer: Path) -> Bundle:
    """Only this boundary sees the synthetic gold. Keep its seal separate from the run."""
    result = _evaluate(bundle, reference)
    original = hotpot.execute(scorer, result["official"], result["gold"])
    if (original["error"] is not None or original["returncode"] != 0
            or any(abs(original["metrics"][k] - v) > hotpot.TOLERANCE
                   for k, v in result["diagnostics"]["macro"].items())):
        raise DataError("OFFICIAL_MISMATCH")
    return Bundle.seal(dict(run=bundle.data, checksum=bundle.checksum, reference=reference,
                            evaluation=result, original=original))


def _replay(bundle: Bundle) -> dict:
    """Recompute from the sealed inputs only, comparing against the pinned official result."""
    bundle.verify()
    data = bundle.data
    if "evaluation" not in data:
        return verify_run(bundle)[0]
    result = _evaluate(Bundle(data["run"], data["checksum"]), data["reference"])
    original = data["original"]
    if (original["error"] is not None or original["returncode"] != 0
            or digest(result) != digest(data["evaluation"]) or original["upstream"] != hotpot.UPSTREAM
            or original["prediction_digest"] != digest(result["official"])
            or original["gold_digest"] != digest(result["gold"])
            or hotpot.parse_metrics(original["stdout"]) != original["metrics"]
            or any(abs(original["metrics"][k] - v) > hotpot.TOLERANCE
                   for k, v in result["diagnostics"]["macro"].items())):
        raise DataError("SCORE_DRIFT")
    return result


def replay(bundle: Bundle, *, with_usage: bool = False) -> dict:
    """Never debit a ledger. Report prior work separately from this disconnected read."""
    try:
        result = _replay(bundle)
        if not with_usage:
            return result
        data = bundle.data
        run = data["run"] if "evaluation" in data else data
        return dict(result=result, historical_work=run["work"], replay_work=usage([], []))
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
        raise DataError("INVALID_REPLAY_RECORD") from exc
