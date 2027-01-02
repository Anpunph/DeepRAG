"""Typed dispatch with a mock-only default. Re-enter a completed operation from its projected receipt."""
import asyncio
import json
import time
from dataclasses import asdict, dataclass
from typing import Callable

import httpx

from deeprag.config import CONFIGS, SETTINGS
from deeprag.data.contracts import DataError, canonical, digest
from deeprag.experiments.rerank_calls import usage as rerank_usage
from deeprag.generation import qwen
from deeprag.generation.budget import Usage, charge, usage_of
from deeprag.generation.offline import _object, _reject_constant
from deeprag.query.contracts import Receipt
from deeprag.query.tasks import (
    Result, TaskRequest, _parse, _profiles, prepare, _BRIDGE_SCHEMA, _DECOMPOSITION, _validate,
)
from deeprag.retrieval import embedding, rerank
from deeprag.retrieval.dense import sha

from .ledger import Cap, Journal
from .profile import FEEDBACK_TASKS, PATHS, SERVICES

_STRUCTURED = {"plan": _DECOMPOSITION, "bridge": _BRIDGE_SCHEMA}


def _usage(task: str, data: dict) -> tuple[int, int]:
    if task == "embed":
        usage = data.get("usage")
        n = usage.get("total_tokens") if type(usage) is dict else None
        if (type(n) is not int or n < 0 or usage.get("prompt_tokens", n) != n
                or usage.get("completion_tokens", 0) != 0):
            raise DataError("INVALID_USAGE")
        return n, 0
    if task == "rerank":
        values = rerank_usage(data)
        n = sum(values["tokens"])
        if values["tokens"][2] or sum(values.get("billed_units", [])) > n:
            raise DataError("INVALID_USAGE")
        return n, 0
    used = usage_of(data.get("usage"))
    return used.total, charge(SETTINGS.llm, used)


def _project(task: str, data: dict, pairs: int, bound: int, output: int, payload: bytes) -> dict:
    """Whitelist only fields required by existing parsers. No headers or hidden reasoning."""
    if task == "embed":
        embedding.parse(data, 1)
        return {"model": data["model"], "usage": {"total_tokens": data["usage"]["total_tokens"]},
                "data": [{"index": 0, "embedding": data["data"][0]["embedding"]}]}
    if task == "rerank":
        scores = rerank.parse(data, pairs)
        keys = ("input_tokens", "output_tokens", "image_tokens")
        meta = {k: dict(zip(keys, v, strict=True)) for k, v in rerank_usage(data).items()}
        return {"model": rerank.MODEL.model, "meta": meta, "results": [
            {"index": i, "relevance_score": s} for i, s in enumerate(scores)]}
    if data.get("model") != SETTINGS.llm.model or "error" in data:
        raise DataError("RESPONSE_MODEL_MISMATCH")
    used = usage_of(data["usage"])
    if not 0 < used.prompt <= bound or not 0 < used.completion <= output + 10:
        raise DataError("USAGE_LIMIT")
    message = qwen._response(data, used)
    content = message.text
    usage = dict(prompt_tokens=used.prompt, completion_tokens=used.completion,
                 total_tokens=used.total, prompt_tokens_details={"cached_tokens": used.cached})
    if used.reasoning is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": used.reasoning}
    kind = task.removesuffix("_after")
    if message.finish_reason == "stop" and kind in ("evidence", "verification", "feedback"):
        # Use the actual request schema. Retain the failure code, not unvalidated text.
        schema = json.loads(payload)["response_format"]["json_schema"]["schema"]
        try:
            content = canonical(_parse(content, schema)).decode()
        except DataError as exc:
            return dict(model=SETTINGS.llm.model, usage=usage, validation_error=exc.code)
    elif message.finish_reason == "stop":
        try:
            parsed = json.loads(content, object_pairs_hook=_object, parse_constant=_reject_constant)
            if kind in _STRUCTURED:
                _validate(parsed, _STRUCTURED[kind])
            elif not isinstance(parsed, dict) or parsed.keys() - {"answer", "citations"}:
                content = "{}"
        except DataError:
            content = "{}"
        except (ValueError, RecursionError):
            content = "{"
    finish = "content_filter" if message.finish_reason == "refusal" else message.finish_reason
    return dict(model=SETTINGS.llm.model, usage=usage, choices=[
        dict(finish_reason=finish, message=dict(role="assistant", content=content))])


def chat_limit(task: str, body: bytes) -> tuple[Cap, int, int]:
    obj = json.loads(body)
    kind = task.removesuffix("_after")
    names = {"plan": "plan_v2", "bridge": "bridge_v1", "answer": "answer_citations",
             "evidence": "evidence_v3", "verification": "verification_v3", "feedback": "feedback_v1"}
    model = SETTINGS.llm
    if (kind not in names or obj["response_format"]["json_schema"]["name"] != names[kind]
            or obj["model"] != model.model
            or obj["enable_thinking"] is not False or obj["stream"] is not False):
        raise DataError("WRONG_TASK")
    output = obj["max_completion_tokens"]
    answer = kind == "answer"
    bound = qwen.input_bound(obj) if answer else len(body) + 128
    if bound > (2048 if answer else 4096) or not 1 <= output <= 512:
        raise DataError("INPUT_LIMIT")
    limit = Cap(1, bound + output + 10, 0, charge(model, Usage(bound, 0, output + 10, None)))
    return limit, bound, output


def token_split(task: str, output: dict) -> tuple[int, int]:
    if task == "embed":
        return _usage(task, output)[0], 0
    if task == "rerank":
        inputs, outputs, _ = rerank_usage(output)["tokens"]
        return inputs, outputs
    used = usage_of(output["usage"])
    return used.prompt, used.completion


def check_charge(row: dict) -> None:
    """Check the receipt independently of the mutable reservation / settlement row."""
    receipt = row["receipt"]
    cap = Cap(**row["reserved"])
    state = receipt["outcome"]
    status = receipt["http"]
    if state == "settled":
        result = receipt["output"]
        tokens, nominal = _usage(row["task"], result)
        if (status != 200 or receipt["reason"] is not None or not tokens
                or tokens > cap.tokens or nominal > cap.nominal
                or result["model"] != getattr(SETTINGS, row["service"]).model):
            raise DataError("INVALID_SETTLEMENT")
    elif state == "retry":
        reasons = {429: "RATE_LIMIT", 503: "UNAVAILABLE", None: "NOT_SENT"}
        if (status not in reasons or receipt["reason"] != reasons[status]
                or receipt["output"] is not None or row["attempt"] != 1):
            raise DataError("RETRY_DRIFT")
        tokens = nominal = 0
    else:
        raise DataError("INCOMPLETE_CALLS")
    expected = Cap(1, tokens, cap.pairs if status is not None else 0, nominal)
    if digest(receipt["cost"]) != digest(asdict(expected)):
        raise DataError("CHARGE_DRIFT")
    split = token_split(row["task"], result) if state == "settled" else (0, 0)
    if digest(receipt["measured"]) != digest(split if status is not None else None):
        raise DataError("USAGE_DRIFT")


@dataclass(frozen=True)
class JournalTasks:
    """Structured calls bound to one operation in the trial's existing gateway."""
    gateway: "Gateway"
    task: str
    parent: str

    async def exchange(self, request: TaskRequest) -> Result:
        body, identity, limits, schema = prepare(request, _profiles(CONFIGS), SETTINGS.llm)
        if self.task in FEEDBACK_TASKS and identity[-1] > limits.max_input_tokens:
            raise DataError("INPUT_BUDGET")
        data = await self.gateway.chat(self.task, self.parent, body)
        used = usage_of(data["usage"])
        receipt = Receipt(*identity, used)
        if "validation_error" in data:
            return Result(receipt, None, data["validation_error"])
        message = qwen._response(data, used)
        if self.task in FEEDBACK_TASKS and message.finish_reason != "stop":
            code = "SERVICE_REFUSAL" if message.finish_reason == "refusal" else "INCOMPLETE_OUTPUT"
            return Result(receipt, None, code)
        if message.finish_reason == "refusal":
            raise DataError("SERVICE_REFUSAL")
        try:
            return Result(receipt, _parse(message.text, schema), None)
        except DataError as exc:
            return Result(receipt, None, exc.code)


class Gateway:
    def __init__(self, journal: Journal, transport: httpx.MockTransport,
                 interrupt: Callable[[str], None]) -> None:
        if type(transport) is not httpx.MockTransport:
            raise DataError("MOCK_REQUIRED")
        self.journal, self.transport, self.interrupt = journal, transport, interrupt
        self.failure = None

    async def chat(self, task: str, parent: str, body: bytes) -> dict:
        limit, bound, output = chat_limit(task, body)
        return await self.exchange(task, task, parent, body, limit, bound, output)

    async def plan(self, root):
        from deeprag.query import Planner
        return await Planner(self.mock("plan", root)).plan(self.journal.trial.item.question)

    async def bind(self, plan, window, dependency):
        from deeprag.query import Planner
        return await Planner(self.mock("bridge", dependency)).bind(plan, window)

    def mock(self, task: str, parent: str) -> httpx.MockTransport:
        async def handler(request: httpx.Request) -> httpx.Response:
            if ("authorization" in request.headers
                    or str(request.url) != SETTINGS.llm.base_url + PATHS["llm"]):
                raise DataError("UNSAFE_REQUEST")
            try:
                result = await self.chat(task, parent, request.content)
            except DataError as exc:
                # Planner collapses transport errors. Preserve the ledger's terminal cause.
                self.failure = exc.code
                raise
            return httpx.Response(200, json=result)
        return httpx.MockTransport(handler)

    async def before_send(self, row: dict, limit: Cap) -> None:
        """Live cohorts additionally share limits across independent sample journals."""

    async def exchange(self, step: str, task: str, parent: str, payload: bytes, limit: Cap,
                       bound: int = 0, output: int = 0, cache: str | None = None) -> dict:
        journal = self.journal
        while True:
            try:
                row = journal.reserve(step, task, sha(payload), parent, limit, cache)
            except DataError as exc:
                if exc.code != "CACHE_BUSY" or journal.remaining() <= 0:
                    raise
                await asyncio.sleep(.01)
                continue
            if row["state"] == "reserved":
                self.interrupt("reserved")
                await self.before_send(row, limit)
                while "wait" in (dispatch := journal.transition(row, "sent")):
                    if dispatch["wait"] >= journal.remaining():
                        raise DataError("DEADLINE")
                    await asyncio.sleep(dispatch["wait"])
                self.interrupt("dispatched")
                row = await self._receive(dispatch, payload, limit, bound, output)
                self.interrupt("received")
            if row["state"] in ("received", "settled") and row["receipt"]["outcome"] != "failed":
                check_charge(row)
            if row["state"] == "received":
                receipt = row["receipt"]
                row = journal.transition(row, receipt["outcome"], cost=receipt["cost"],
                                         settled=time.time())
                self.interrupt("settled")
                if row["state"] == "retry":
                    continue
            if row["state"] == "settled":
                return row["receipt"]["output"]
            if row["state"] == "failed":
                raise DataError(row["receipt"]["reason"])
            raise DataError("FROZEN")

    async def _send(self, request: httpx.Request, service: str) -> httpx.Response:
        if type(self.transport) is not httpx.MockTransport:
            raise DataError("MOCK_REQUIRED")
        return await self.transport.handle_async_request(request)

    async def _receive(self, row: dict, payload: bytes, limit: Cap,
                       bound: int, output: int) -> dict:
        journal = self.journal
        task = row["task"]
        model = getattr(SETTINGS, SERVICES[task])
        url = model.base_url + PATHS[row["service"]]
        if sha(payload) != row["request"]:
            raise DataError("REQUEST_REPLACED")
        request = httpx.Request("POST", url, content=payload, headers={"Content-Type": "application/json"})
        retry_at = 0
        status = http_reason = None
        stage = "TRANSPORT"
        try:
            async with asyncio.timeout(min(journal.profile.timeout_seconds, journal.remaining())):
                reply = await self._send(request, row["service"])
                status = reply.status_code
                if status != 200:
                    http_reason = qwen._http_error(status, {})
                raw = await reply.aread()
            stage = "RESPONSE_BODY"
            if len(raw) > 4_194_304:
                raise DataError("OVERSIZED_RESPONSE")
            data = json.loads(raw, object_pairs_hook=_object, parse_constant=_reject_constant)
            if not isinstance(data, dict):
                raise DataError("INVALID_RESPONSE")
            if status != 200:
                http_reason = qwen._http_error(status, data)
            stage = "USAGE_PARSE"
            tokens, nominal = _usage(task, data)
            measured = token_split(task, data)
            stage = "USAGE_CHECK"
            if (tokens > limit.tokens or nominal > limit.nominal
                    or status == 200 and not tokens):
                raise DataError("USAGE_LIMIT")
            reason = http_reason
            if reason == "RATE_LIMIT":
                stage = "RETRY_AFTER"
                retry_at = time.time() + embedding._delay(reply.headers.get("retry-after"))
        except (httpx.ConnectError, httpx.PoolTimeout):
            tokens, nominal, status, reason = 0, 0, None, "NOT_SENT"
            measured = None
        except (httpx.HTTPError, TimeoutError, DataError, ValueError, AttributeError,
                TypeError, RecursionError) as exc:
            # Preserve the reservation. Never persist exception text, headers or response bodies.
            journal.transition(row, "unknown", reason="UNKNOWN_USAGE", http=status,
                               http_reason=http_reason, exception=type(exc).__name__,
                               cause=exc.code if isinstance(exc, DataError) else stage)
            raise DataError("UNKNOWN_USAGE") from None
        cost = Cap(1, tokens, limit.pairs if status is not None else 0, nominal)
        result = None
        if status == 200:
            try:
                result = _project(task, data, limit.pairs, bound, output, payload)
            except DataError as error:
                reason = error.code
        retry = (reason in ("RATE_LIMIT", "UNAVAILABLE", "NOT_SENT")
                 and tokens == 0 and row["attempt"] <= journal.profile.max_retries)
        if retry and not retry_at:
            retry_at = time.time() + .5
        receipt = dict(outcome="retry" if retry else "failed" if reason else "settled",
                       http=status, reason=reason, output=result, cost=asdict(cost),
                       measured=list(measured) if measured is not None else None,
                       binding=row["binding"], attempt=row["attempt"])
        return journal.transition(row, "received", receipt=receipt, cooldown=retry_at,
                                  receipt_digest=digest(receipt), received=time.time())
