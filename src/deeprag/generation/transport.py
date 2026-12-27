"""In-memory B02 exchanges or approved, ledger-bound real-time Beijing requests."""

import asyncio
import hashlib
import os
import re
import ssl
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable, Mapping

import httpx

from deeprag.config import B03_REQUEST, CONFIGS, TRUST, LLM, Service, Settings
from deeprag.data.contracts import DataError

from .budget import CallLedger, Claim

PATH = "/chat/completions"


@dataclass(frozen=True)
class Reply:
    status: int
    body: bytes = field(repr=False)
    retry_after: str | None = None


Transport = Callable[[bytes], Awaitable[Reply]] | Callable[[bytes, Claim], Awaitable[Reply]]


class NotSent(Exception):
    """Only a confirmed connection failure before sending any HTTP bytes."""


def _credential(model: LLM, folder: Path, environment: Mapping[str, str]) -> str:
    model.verify("llm")
    name = model.api_key_env
    local = folder / ".env.local"
    found = []
    try:
        if local.is_symlink() or local.exists() and not local.is_file():
            raise DataError("INVALID_CREDENTIAL_FILE")
        if local.is_file():
            with local.open(encoding="utf-8") as lines:
                for line in lines:
                    key, sep, value = line.partition("=")
                    if key.strip() == name:
                        found.append(value.strip() if sep else "")
        token = found[0] if found else environment.get(name, "")
    except (OSError, UnicodeError):
        raise DataError("INVALID_CREDENTIAL_FILE") from None
    if len(found) > 1 or not re.fullmatch(r"[a-zA-Z0-9._~-]{1,512}", token):
        raise DataError("INVALID_CREDENTIAL")
    return token


def _check_release(config: Settings, ledger: CallLedger | None = None) -> None:
    config.validate()
    if config.llm.model != TRUST["llm"][2]:
        raise DataError("MODEL_NOT_AUTHORIZED")
    if config.experiment.mode == "online" and ledger is not None and config == ledger.config:
        ledger.check_trial()
        return
    if min(config.budget.max_requests, config.budget.max_total_tokens, config.budget.max_cost_cny) <= 0:
        raise DataError("BUDGET_EXHAUSTED")
    raise DataError("ONLINE_NOT_AUTHORIZED")


def _pool(model: Service, *, online: bool = False) -> httpx.AsyncHTTPTransport:
    limits = httpx.Limits(max_connections=model.concurrency, max_keepalive_connections=model.concurrency)
    # Only the managed Cloud CONNECT relay is eligible. Never inherit arbitrary proxy URLs.
    relay = None
    if online:
        relay = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
        if relay and relay.rstrip("/") != "http://proxy:8080":
            raise DataError("UNTRUSTED_PROXY")
    return httpx.AsyncHTTPTransport(retries=0, limits=limits, trust_env=False, proxy=relay,
                                    verify=ssl.create_default_context() if online else True)


@asynccontextmanager
async def chat_session(config: Settings, *, mock: httpx.MockTransport | None = None,
                       ledger: CallLedger | None = None, stop: asyncio.Event | None = None
                       ) -> AsyncIterator[Transport]:
    """A live session requires a trial ledger and one fresh claim per dispatch."""
    config.validate()
    model = config.llm
    model.verify("llm")
    url = model.base_url + PATH
    if mock is None:
        _check_release(config, ledger)
        token = _credential(model, CONFIGS.parent, os.environ)
        backend = _pool(model, online=True)
        headers = {"Authorization": "Bearer " + token}
    elif isinstance(mock, httpx.MockTransport) and ledger is None and config.experiment.mode != "online":
        backend, headers = mock, {}
    else:
        raise DataError("UNTRUSTED_TRANSPORT")
    async with httpx.AsyncClient(transport=backend, follow_redirects=False, trust_env=False,
                                 timeout=model.timeout_seconds, headers=headers) as client:
        async def send(body: bytes, claim: Claim | None = None) -> Reply:
            if ledger is not None:
                fingerprint = hashlib.sha256(body).hexdigest()
                if not ledger.batch and fingerprint != B03_REQUEST:
                    raise DataError("UNAUTHORIZED_DISPATCH")
                await asyncio.to_thread(ledger.begin_dispatch, claim, fingerprint)
                # An earlier in-flight peer may have stopped the batch during the SQL await.
                if ledger.batch and (stop is not None and stop.is_set() or ledger.remaining() <= 0):
                    raise DataError("DISPATCH_STOPPED")
            begin = time.time_ns()
            try:
                async with client.stream("POST", url, content=body,
                                         headers={"Content-Type": "application/json"}) as response:
                    data = bytearray()
                    async for block in response.aiter_bytes():
                        if len(data) + len(block) > 4_194_304:
                            raise DataError("OVERSIZED_RESPONSE")
                        data.extend(block)
                    return Reply(response.status_code, bytes(data), response.headers.get("retry-after"))
            except (httpx.ConnectError, httpx.PoolTimeout):
                raise NotSent from None
            except httpx.TimeoutException:
                raise TimeoutError from None
            except httpx.HTTPError:
                raise DataError("TRANSPORT_UNKNOWN") from None
            finally:
                if ledger is not None and ledger.batch and claim is not None:
                    ledger.http_intervals[claim.number] = (begin, time.time_ns())

        yield send
