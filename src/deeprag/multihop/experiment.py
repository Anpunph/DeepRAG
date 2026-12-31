"""Trusted Python entry point. No gold or credential objects in the cohort."""
import asyncio
import json
import os
import re
import time
from contextlib import ExitStack, closing
from dataclasses import asdict, replace

import httpx

from deeprag.config import CONFIGS, SETTINGS
from deeprag.data.contracts import DataError, digest
from deeprag.experiments.ledger import exclusive
from deeprag.generation.offline import QuestionInput
from deeprag.generation import qwen
from deeprag.generation.budget import BLOCKING, usage_of
from deeprag.query.bridge import bridge_request, resolve
from deeprag.query.contracts import BindingResult, Plan, Receipt
from deeprag.query.planning import _compile
from deeprag.query.tasks import PlanRequest, _parse, _profiles, prepare
from deeprag.retrieval.dense import sha
from deeprag.retrieval.chunks import Chunk
from deeprag.retrieval.lite import Lite

from .calls import Gateway
from .ledger import Batch, Budget, Journal
from .profile import ADAPTIVE, E5_V2, E6_V2, PATHS, Profile, Trial, configuration, profile, scope_for
from .retrieval import Resources, ScopedBM25
from .runner import Bundle, Execution, run_two_hops


def live_profile(encoder: str, scorer: str) -> Profile:
    """Only use externally verified deployments or an approved common rebuild window."""
    if any(not x.strip() or x.startswith("synthetic") for x in (encoder, scorer)):
        raise DataError("UNPROVEN_SPACE")
    return replace(profile(), version="p306-live-v1", mode="online", paid_cny=2,
                   embedding_revision=encoder, rerank_revision=scorer)


def schedule(split: str, protocol: str, comparison: str) -> tuple[str, ...]:
    mixed = (split, protocol) == ("Mixed", "Mixed")
    if not mixed and (split not in ("Smoke", "Development") or protocol not in ("Distractor", "Pooled")):
        raise DataError("WRONG_SCOPE")
    if comparison in ("e6", "e6_v2"):
        return (comparison + "_natural",)
    if comparison == "adaptive_natural":
        return ("e4_natural", "e5_natural", "e6_natural")
    if comparison == "adaptive_equal" and split == "Development":
        return ("e4_equal", "e5_equal", "e6_equal")
    if mixed and comparison != "e6_v2_natural":
        raise DataError("INVALID_COMPARISON")
    if comparison in (*E5_V2, *E6_V2) and (comparison.endswith("_natural") or split == "Development"):
        return (comparison.replace("_v2_", "_"), comparison)
    if comparison == "equal" and split == "Development":
        return ("e4_equal", "e5_equal")
    if comparison != "natural":
        raise DataError("INVALID_COMPARISON")
    raw = ("e5_raw",) if (split, protocol) == ("Development", "Pooled") else ()
    return ("e4_natural", "e5_natural") + raw


def frozen_inputs(split: str, protocol: str) -> list[tuple[QuestionInput, tuple[Chunk, ...]]]:
    """Trusted builder only. Keep labels and reverse mappings out of inference."""
    if (split, protocol) == ("Mixed", "Mixed"):
        from deeprag.experiments.mixed import live_inputs

        return list(live_inputs())

    from deeprag.experiments.dense_inputs import E1, SOURCE
    from deeprag.experiments.retrieval import load_run

    schedule(split, protocol, "natural")
    if sha((SOURCE / "checksums.json").read_bytes()) != E1:
        raise DataError("CHANGED_BASELINE")
    manifest, labels, scopes, _, _ = load_run(SOURCE, split, protocol)
    chunks = {v: tuple(sorted(s["catalog"].values(), key=lambda c: c.chunk_id))
              for v, s in scopes.items()}
    return [(QuestionInput(k, labels[k]["question"]), chunks[labels[k]["corpus_version"]])
            for k in manifest["participants"]]


def preflight(run_id: str, cases: list[tuple[Trial, Resources]], ids: list[str],
              comparison: str, budget: Budget, deployment: Profile | None = None):
    """One frozen split/protocol per call. ids comes from the trusted split manifest."""
    budget.validate()
    if not ids or len(set(ids)) != len(ids) or [t.item.sample_id for t, _ in cases] != ids:
        raise DataError("INCOMPLETE_COHORT")
    scope = cases[0][0].scope
    arms = schedule(scope.split, scope.protocol, comparison)
    if any(a in (*ADAPTIVE, *E5_V2) and a not in budget.arms for a in arms):
        raise DataError("INVALID_BUDGET")
    p = deployment or replace(profile(), version="p306-mock-v1")
    if deployment is not None:
        if len(arms) == 1 or (scope.protocol == "Mixed" and cases[0][0].backend != "lite"):
            raise DataError("MOCK_REQUIRED")
        if (p != live_profile(p.embedding_revision, p.rerank_revision)
                or scope.split == "Smoke" and len(ids) != 20
                or scope.split == "Development" and len(ids) != 100):
            raise DataError("LIVE_COHORT")
        frozen = frozen_inputs(scope.split, scope.protocol)
        if len(ids) != len(frozen):
            raise DataError("INCOMPLETE_COHORT")
        for (item, chunks), (trial, _) in zip(frozen, cases, strict=True):
            expected = scope_for(scope.split, scope.protocol, item.sample_id, chunks)
            if trial.item != item or trial.scope != expected:
                raise DataError("CHANGED_BASELINE")
        p = replace(p, online_requests=budget.total.requests)
    jobs = []
    for i, (base, resources) in enumerate(cases):
        if (base.scope.split, base.scope.protocol) != (scope.split, scope.protocol):
            raise DataError("WRONG_SCOPE")
        if deployment and (base.meter != "pinned" or base.backend != "lite"
                           or type(resources.backend) is not Lite or resources.meter != "pinned"
                           or resources.backend.build or resources.index.name not in resources.backend.ready):
            raise DataError("LIVE_ASSETS")
        base.validate(resources.index, p)
        if arms[-1] in ADAPTIVE:
            offset = i % len(arms)
            order = arms[offset:] + arms[:offset]
        else:
            order = (arms[:2][::-1] if i % 2 else arms[:2]) + arms[2:]
        jobs.extend((replace(base, arm=arm), resources) for arm in order)
    binding = digest([run_id, asdict(p), configuration(), asdict(budget),
                      [asdict(t) for t, _ in jobs]])
    return binding, p, jobs


class _LiveClient(httpx.AsyncClient):
    """Share limits across sample journals within one live cohort."""
    def __init__(self, budget, timeout):
        super().__init__(timeout=timeout, follow_redirects=False)
        self.slots = {s: asyncio.Semaphore(getattr(SETTINGS, s).concurrency) for s in PATHS}
        self.recent = {s: [] for s in PATHS}
        self.cooldown = dict.fromkeys(PATHS, 0.)
        self.remaining = asdict(budget)
        self.stopped = False
        self.frames = {}

    def account(self, row, cost, reserved=None):
        """One event-loop turn checks and debits all limits, or refunds the unused part."""
        arm = "e5_natural" if row["arm"] == "e5_raw" else row["arm"]
        limits = (self.remaining["total"], self.remaining["services"][row["service"]],
                  self.remaining["arms"][arm])
        delta = {k: n - (reserved[k] if reserved else 0) for k, n in cost.items()}
        for key, amount in delta.items():
            if any(limit[key] < amount for limit in limits):
                raise DataError("BUDGET_" + key.upper())
        for limit in limits:
            for key, amount in delta.items():
                limit[key] -= amount

    def restore(self, row):
        # Unsent reservations pass through admit once when resumed.
        if row["state"] in ("reserved", "cached"):
            return
        self.account(row, row["cost"])
        if row["state"] in ("sent", "unknown", "received"):
            raise DataError("FROZEN")
        if row.get("receipt", {}).get("reason") in BLOCKING:
            raise DataError("DISPATCH_STOPPED")
        if row.get("sent", 0) > time.time() - 60:
            self.recent[row["service"]].append([row["sent"], row["cost"]["tokens"]])

    async def admit(self, row, cap):
        service = row["service"]
        rpm, tpm = ((SETTINGS.llm.rpm, SETTINGS.llm.tpm) if service == "llm" else (120, 200000))
        recent = self.recent[service]
        while True:
            if self.stopped:
                raise DataError("DISPATCH_STOPPED")
            now = time.time()
            recent[:] = [r for r in recent if r[0] > now - 60]
            wait = self.cooldown[service] - now
            if len(recent) >= rpm or sum(r[1] for r in recent) + cap.tokens > tpm:
                wait = max(wait, recent[0][0] + 60 - now)
            if wait <= 0:
                break
            await asyncio.sleep(wait)
        self.account(row, asdict(cap))
        recent.append([now, cap.tokens])
        return recent[-1]


class _ExperimentGateway(Gateway):
    """Only the approved runner constructs a network client. Reuse attempt accounting."""
    def __init__(self, journal, client, mock):
        self.journal, self.client, self.transport = journal, client, mock
        self.failure = None
        self.interrupt = lambda _: None

    async def _send(self, request: httpx.Request, service: str) -> httpx.Response:
        if self.client is None:
            return await super()._send(request, service)
        model = getattr(SETTINGS, service)
        model.verify(service)
        if str(request.url) != model.base_url + PATHS[service]:
            raise DataError("UNTRUSTED_SERVICE")
        request.headers["Authorization"] = "Bearer " + _key(service)
        try:
            return await self.client.send(request, follow_redirects=False)
        finally:
            request.headers.pop("Authorization", None)

    async def exchange(self, step, task, parent, payload, limit, bound=0, output=0, cache=None):
        if self.client is None:
            return await super().exchange(step, task, parent, payload, limit, bound, output, cache)
        from .profile import SERVICES
        service = SERVICES[task]
        async with self.client.slots[service]:
            return await super().exchange(step, task, parent, payload, limit, bound, output, cache)

    async def before_send(self, row, limit):
        if self.client is not None:
            self.slot = await self.client.admit(row, limit)

    async def _receive(self, row, payload, limit, bound, output):
        if self.client is None:
            return await super()._receive(row, payload, limit, bound, output)
        client, service = self.client, row["service"]
        try:
            response = await super()._receive(row, payload, limit, bound, output)
            receipt = response["receipt"]
            client.account(row, receipt["cost"], row["reserved"])
            self.slot[1] = receipt["cost"]["tokens"]
            client.cooldown[service] = max(client.cooldown[service], response["cooldown"])
            if receipt["reason"] in BLOCKING:
                client.stopped = True
            return response
        except BaseException:
            client.stopped = True
            raise

    async def chat(self, task, parent, body):
        if self.client is None or task != "answer":
            return await super().chat(task, parent, body)
        obj = json.loads(body)
        user = obj["messages"][-1]
        frame = digest({**obj, "messages": [obj["messages"][0], {"role": user["role"]}]})
        # A full prompt from this identical frame overestimates the fixed overhead.
        # Keep the complete variable UTF-8 byte ceiling and 64 formatting tokens.
        frames = self.client.frames
        if qwen.input_bound(obj) > 2048 and frame in frames:
            bound = frames[frame] + len(user["content"].encode()) + 64
            if bound > 2048:
                raise DataError("INPUT_LIMIT")
            from deeprag.generation.budget import Usage, charge
            from .ledger import Cap
            output = obj["max_completion_tokens"]
            cap = Cap(1, 2048 + output + 10, 0,
                      charge(SETTINGS.llm, Usage(2048, 0, output + 10, None)))
            return await self.exchange(task, task, parent, body, cap, 2048, output)
        result = await super().chat(task, parent, body)
        frames[frame] = min(frames.get(frame, 2048), usage_of(result["usage"]).prompt)
        return result

    async def propose(self, task, parent, request):
        body, identity, _, schema = prepare(request, _profiles(CONFIGS), SETTINGS.llm)
        data = await self.chat(task, parent, body)
        used = usage_of(data["usage"])
        message = qwen._response(data, used)
        receipt = Receipt(*identity, used)
        if message.finish_reason == "refusal":
            raise DataError("SERVICE_REFUSAL")
        try:
            return receipt, _parse(message.text, schema), None
        except DataError as exc:
            return receipt, None, exc.code

    async def plan(self, root):
        question = self.journal.trial.item.question
        receipt, obj, error = await self.propose("plan", root, PlanRequest(question))
        if not error:
            try:
                return _compile(question, receipt, obj)
            except DataError as exc:
                error = exc.code
        return Plan(question, receipt, error=error)

    async def bind(self, plan, window, dependency):
        if not window.sources:
            return BindingResult(window.identity, "missing", "EMPTY_WINDOW")
        receipt, obj, error = await self.propose("bridge", dependency, bridge_request(plan, window))
        if error:
            return BindingResult(window.identity, "missing", error, receipt)
        return resolve(plan, window, receipt, obj)


def _key(service: str) -> str:
    token = os.environ.get(getattr(SETTINGS, service).api_key_env, "")
    if not re.fullmatch(r"[a-zA-Z0-9._~-]{1,512}", token):
        raise DataError("INVALID_CREDENTIAL")
    return token


async def _sample(batch, trial, resources, client, mock, natural, sparse):
    journal = Journal(batch, trial)
    root = digest([batch.binding, asdict(trial)])
    gateway = _ExperimentGateway(journal, client, mock)
    with exclusive(journal.lock):
        journal.recover()
        saved = journal.node("sample", root)
        if saved is not None:
            return saved
        resources.check(trial, gateway)
        start = time.monotonic()
        result = error = plan = None
        try:
            ctx = Execution(gateway, resources, root, sparse)
            if trial.arm in ADAPTIVE:
                from .adaptive import run_adaptive
                result = await run_adaptive(ctx)
            else:
                if trial.arm == "e5_raw":
                    if natural is None:
                        raise DataError("MISSING_PARENT_PLAN")
                    plan = natural
                elif trial.hops == 2:
                    journal.begin("plan", root)
                    plan = await gateway.plan(root)
                if plan:
                    journal.node("plan", root, asdict(plan))
                result = await run_two_hops(plan, ctx)
        except DataError as exc:
            if (exc.code.startswith("BUDGET_") or exc.code in BLOCKING or exc.code in {
                    "FROZEN", "UNKNOWN_USAGE", "DISPATCH_STOPPED", "DEADLINE",
                    "INVALID_CREDENTIAL", "UNTRUSTED_SERVICE"}):
                raise
            error = exc.code
        if result:
            if trial.arm == "e5_raw":
                result["prediction"] = None
            else:
                result["prediction"]["mode"] = journal.profile.mode
        rows = journal.records()
        if any(r["state"] in ("sent", "unknown", "reserved", "received") for r in rows):
            raise DataError("FROZEN")
        costs = {}
        for service in PATHS:
            attempts = [r for r in rows if r["service"] == service and r["state"] != "cached"]
            costs[service] = {k: sum(r["cost"][k] for r in attempts)
                              for k in ("requests", "tokens", "nominal", "pairs")}
        sample = dict(trial=asdict(trial), result=result, error=error, costs=costs,
                      seconds=time.monotonic() - start,
                      hits=sum(r["state"] == "cached" for r in rows),
                      retries=sum(r["state"] == "retry" for r in rows),
                      candidates=sum(t["work"]["candidates"] for t in (result or {}).get("traces", [])),
                      logical_pairs=sum(t["work"]["pairs"] for t in (result or {}).get("traces", [])))
        journal.node("sample", root, sample)
        return sample


async def experiment(run_id: str, cases: list[tuple[Trial, Resources]], ids: list[str],
                     comparison: str, budget: Budget, *, mock: httpx.MockTransport | None = None,
                     deployment: Profile | None = None, approved_binding: str | None = None,
                     data_and_free_limits_confirmed: bool = False) -> Bundle:
    """Pass an explicit MockTransport OR an approved live deployment, never both."""
    ids = list(ids)
    if deployment is not None and (not approved_binding or mock is not None
                                   or data_and_free_limits_confirmed is not True):
        raise DataError("ONLINE_NOT_AUTHORIZED")
    binding, p, jobs = preflight(run_id, cases, ids, comparison, budget, deployment)
    live = deployment is not None
    if live:
        if approved_binding != binding or not p.online_requests:
            raise DataError("ONLINE_NOT_AUTHORIZED")
        for service in PATHS:
            getattr(SETTINGS, service).verify(service)
            _key(service)
    elif type(mock) is not httpx.MockTransport:
        raise DataError("MOCK_REQUIRED")

    client = _LiveClient(budget, p.timeout_seconds) if live else None
    width = len(jobs) // len(ids) if live else len(jobs)
    groups = []
    locks = ExitStack()
    slots = asyncio.Semaphore(SETTINGS.llm.concurrency)

    shared = None

    async def run_group(batch, group):
        samples = []
        async with slots:
            with ExitStack() as local:
                sparse = shared
                for trial, resources in group:
                    # Distractor changes scope between questions, never between arms.
                    if sparse is None or sparse.index.version != trial.index:
                        local.close()
                        sparse = local.enter_context(closing(ScopedBM25(resources.index)))
                    natural = None
                    if trial.arm == "e5_raw":
                        parent = replace(trial, arm="e5_natural")
                        journal = Journal(batch, parent)
                        root = digest([batch.binding, asdict(parent)])
                        if journal.node("plan", root):
                            # Reparse the settled proposal, never dispatch a second plan.
                            gateway = _ExperimentGateway(journal, None, None)
                            natural = await gateway.plan(root)
                    samples.append(await _sample(batch, trial, resources, client, mock,
                                                 natural, sparse))
        return samples

    try:
        if jobs[0][0].scope.protocol == "Pooled":
            shared = locks.enter_context(closing(ScopedBM25(jobs[0][1].index)))
        for start in range(0, len(jobs), width):
            group = jobs[start:start + width]
            suffix = f"-{start // width}" if live else ""
            batch = Batch.approve("p306-" + run_id + suffix,
                                  [(t, r.index) for t, r in group], budget,
                                  experiment=p, cohort=binding)
            locks.enter_context(exclusive(batch.root))
            if live:
                with batch.transaction(group[0][0]) as state:
                    for history in state["calls"].values():
                        for row in history:
                            client.restore(row)
            groups.append((batch, group))
        if live:
            for recent in client.recent.values():
                recent.sort()
        # First pair verifies the service contract before widening concurrency.
        samples = await run_group(*groups[0])
        if live and any(r["error"] for r in samples):
            raise DataError("FIRST_PAIR_FAILED")
        results = await asyncio.gather(*(run_group(*g) for g in groups[1:]), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
            samples.extend(result)
    finally:
        locks.close()
        if client:
            await client.aclose()
    return Bundle.seal(dict(run=run_id, mode=p.mode, binding=binding, ids=ids,
                            comparison=comparison, samples=samples, profile=asdict(p),
                            config=configuration(), budget=asdict(budget)))
