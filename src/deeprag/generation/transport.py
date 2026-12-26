"""A single HTTPS exchange. B02 has no live release or credential-bearing CLI."""

import os
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable, Mapping

import httpx

from deeprag.config import CONFIGS, TRUST, LLM, Settings
from deeprag.data.contracts import DataError

PATH = "/chat/completions"


@dataclass(frozen=True)
class Reply:
    status: int
    body: bytes = field(repr=False)
    retry_after: str | None = None


Transport = Callable[[bytes], Awaitable[Reply]]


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


def _check_release(config: Settings) -> None:
    config.validate()
    if config.llm.model != TRUST["llm"][2]:
        raise DataError("MODEL_NOT_AUTHORIZED")
    if min(config.budget.max_requests, config.budget.max_total_tokens, config.budget.max_cost_cny) <= 0:
        raise DataError("BUDGET_EXHAUSTED")
    # No B03 authorization, verified free-tier stop or tokenizer bound. YAML cannot grant release.
    raise DataError("ONLINE_NOT_AUTHORIZED")


def _pool(model: LLM) -> httpx.AsyncHTTPTransport:
    limits = httpx.Limits(max_connections=model.concurrency, max_keepalive_connections=model.concurrency)
    return httpx.AsyncHTTPTransport(retries=0, limits=limits, trust_env=False)


@asynccontextmanager
async def chat_session(config: Settings, *, mock: httpx.MockTransport | None = None
                       ) -> AsyncIterator[Transport]:
    """One client per run. Only a MockTransport can pass the B02 offline gate."""
    config.validate()
    model = config.llm
    model.verify("llm")
    url = model.base_url + PATH
    if mock is None:
        _check_release(config)
        token = _credential(model, CONFIGS.parent, os.environ)
        backend = _pool(model)
        headers = {"Authorization": "Bearer " + token}
    elif isinstance(mock, httpx.MockTransport):
        backend, headers = mock, {}
    else:
        raise DataError("UNTRUSTED_TRANSPORT")
    async with httpx.AsyncClient(transport=backend, follow_redirects=False, trust_env=False,
                                 timeout=model.timeout_seconds, headers=headers) as client:
        async def send(body: bytes) -> Reply:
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

        yield send
