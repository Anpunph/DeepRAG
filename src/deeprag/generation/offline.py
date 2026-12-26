"""Pure offline contracts. Neither a client nor a fallback provider exists here."""

import json
from dataclasses import asdict, dataclass
from typing import Protocol

from deeprag.data.contracts import DataError, digest
from deeprag.retrieval.chunks import Chunk

MOCK_VERSION = "mock-digest-first-two-v1"
PACKING = {"version": "whole-ranked-lines-v1", "top_k": 10, "budget": 1200,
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


def pack(item: QuestionInput, hits: list[Chunk], *, top_k: int = 10, budget: int = 1200) -> Packed:
    """Charge the exact rendered passage string, including markers and separators."""
    if type(top_k) is not int or top_k < 1 or type(budget) is not int or budget < 0:
        raise DataError("INVALID_PACKING")
    mapping, skipped, seen = {}, [], set()
    context = ""
    selected = []
    for chunk in hits[:top_k]:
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
            if heading:
                selected.append(chunk.chunk_id)
            context += line
            heading = ""
            mapping[token] = ref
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


def parse(key: str, result: GenerationResult, allowed: tuple[str, ...]) -> Prediction:
    def failure(code: str) -> Prediction:
        return Prediction(key, "mock", None, None, code)

    if result.finish_reason != "stop":
        return failure({"refusal": "REFUSAL", "empty_context": "EMPTY_CONTEXT",
                        "timeout": "TIMEOUT"}.get(result.finish_reason, "BAD_RESPONSE"))
    try:
        data = json.loads(result.text, object_pairs_hook=_object)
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
    return Prediction(key, "mock", answer, refs, error)


def generate(item: QuestionInput, context: Packed, adapter: Generator
             ) -> tuple[Prediction, GenerationResult]:
    try:
        response = adapter.generate(context.request)
    except TimeoutError:
        response = GenerationResult("", "timeout")
    return parse(item.sample_id, response, context.request.allowed), response
