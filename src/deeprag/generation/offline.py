"""Pure offline contracts. Neither a client nor a fallback provider exists here."""

import json
from dataclasses import asdict, dataclass
from typing import Callable, Protocol

from deeprag.config import SETTINGS
from deeprag.data.contracts import DataError, digest
from deeprag.retrieval.chunks import Chunk

MOCK_VERSION = "mock-digest-first-two-v1"
ONLINE_VERSION = "dashscope-chat-b03-v1"
PACKING = {"version": "whole-ranked-lines-v1", "top_k": SETTINGS.retrieval.top_k,
           "budget": SETTINGS.context.budget,
           "unit": "Unicode code points", "separator": "\n", "overflow": "skip sentence"}


@dataclass(frozen=True, slots=True)
class QuestionInput:
    sample_id: str
    question: str


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    question: str
    context: str
    allowed: tuple[str, ...]
    schema: str = "answer-citations-v1"


@dataclass(frozen=True, slots=True)
class GenerationResult:
    text: str
    finish_reason: str
    version: str = MOCK_VERSION
    calls: int = 0
    tokens: int = 0


class Generator(Protocol):
    def generate(self, request: GenerationRequest) -> GenerationResult: ...


@dataclass(frozen=True)
class Prediction:
    sample_id: str
    mode: str
    answer: str | None
    citations: list | None
    error: str | None


@dataclass(frozen=True)
class Packed:
    request: GenerationRequest
    mapping: dict
    stats: dict


def pack(item: QuestionInput, hits: list[Chunk], *,
         top_k: int = SETTINGS.retrieval.top_k, budget: int = SETTINGS.context.budget,
         leaders: tuple[str, ...] = (),
         fits: Callable[[GenerationRequest], bool] | None = None,
         token_skips: set | None = None) -> Packed:
    """Charge the exact rendered passage string, including markers and separators."""
    if type(top_k) is not int or top_k < 1 or type(budget) is not int or budget < 0:
        raise DataError("INVALID_PACKING")
    mapping, skipped, seen = {}, [], set()
    context = ""
    selected = []
    ranked = hits[:top_k]
    # Give each hop leader one line before greedily filling in fused rank order.
    first = [chunk for chunk in ranked if chunk.chunk_id in leaders]
    for pos, chunk in enumerate([*first, *ranked]):
        heading = f"[{chunk.document_title}]\n"
        for i, text in zip(chunk.sentence_ids, chunk.sentences, strict=True):
            identity = chunk.document_id, i
            if identity in seen:
                continue
            seen.add(identity)
            ref = {"chunk_id": chunk.chunk_id, "document_id": chunk.document_id,
                   "title": chunk.document_title, "sent_id": i}
            token = f"S{len(mapping) + 1}"
            line = f"{heading}[{token}] {text}\n"
            if not text.strip() or len(context) + len(line) > budget:
                skipped.append({**ref, "reason": "BUDGET" if text.strip() else "EMPTY"})
                continue
            if fits and not fits(GenerationRequest(item.question, context + line, (*mapping, token))):
                if token_skips is not None:
                    token_skips.add(identity)
                skipped.append({**ref, "reason": "BUDGET"})
                continue
            if chunk.chunk_id not in selected:
                selected.append(chunk.chunk_id)
            context += line
            heading = ""
            mapping[token] = ref
            if pos < len(first):
                break
    request = GenerationRequest(item.question, context, tuple(mapping))
    return Packed(request, mapping, {
        "budget": budget, "used": len(context), "context_digest": digest(context),
        "retrieved": [x.chunk_id for x in hits[:top_k]], "packed": selected,
        "visible_sentences": len(mapping), "skipped": skipped})


class Mock:
    def __init__(self, version: str) -> None:
        if version != MOCK_VERSION:
            raise DataError("UNSUPPORTED_GENERATOR")
        self.version = version

    def generate(self, request: GenerationRequest) -> GenerationResult:
        if not request.allowed:
            return GenerationResult("", "empty_context")
        body = {"answer": "mock-" + digest(asdict(request))[:12],
                "citations": list(request.allowed[:2])}
        return GenerationResult(json.dumps(body, sort_keys=True), "stop")


def _object(pairs: list) -> dict:
    if len(dict(pairs)) != len(pairs):
        raise ValueError
    return dict(pairs)


def _reject_constant(value: str) -> None:
    raise ValueError


def parse(key: str, result: GenerationResult, allowed: tuple[str, ...]) -> Prediction:
    mode = {MOCK_VERSION: "mock", ONLINE_VERSION: "online"}.get(result.version, "simulation")

    def failure(code: str) -> Prediction:
        return Prediction(key, mode, None, None, code)

    if result.finish_reason != "stop":
        reasons = {"refusal": "REFUSAL", "empty_context": "EMPTY_CONTEXT",
                   "length": "TRUNCATED", "timeout": "TIMEOUT"}
        return failure(reasons.get(result.finish_reason, "BAD_RESPONSE"))
    try:
        data = json.loads(result.text, object_pairs_hook=_object, parse_constant=_reject_constant)
        if mode != "mock":
            # Reject unpaired surrogates and non-finite numbers at the provider boundary.
            json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if not isinstance(data, dict) or data.keys() - {"answer", "citations"}:
            return failure("BAD_RESPONSE")
    except (ValueError, TypeError, RecursionError):
        return failure("BAD_RESPONSE")
    answer, refs = data.get("answer"), data.get("citations")
    if not isinstance(answer, str) or not answer.strip():
        answer = None
    error = None if answer else "MISSING_ANSWER"
    if not isinstance(refs, list):
        error = "MISSING_CITATIONS" if "citations" not in data else "BAD_CITATIONS"
        refs = None
    elif any(not isinstance(x, str) or x not in allowed for x in refs):
        error = "UNKNOWN_CITATION"
        if mode != "mock":
            refs = None
    return Prediction(key, mode, answer, refs, error)


def generate(item: QuestionInput, context: Packed, adapter: Generator
             ) -> tuple[Prediction, GenerationResult]:
    try:
        response = adapter.generate(context.request)
    except TimeoutError:
        response = GenerationResult("", "timeout")
    return parse(item.sample_id, response, context.request.allowed), response
