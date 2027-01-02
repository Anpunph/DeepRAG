"""Post-answer checks over the generator's citations, without retrieval or answer repair."""

from collections.abc import Mapping
from dataclasses import dataclass

from deeprag.data.contracts import DataError
from deeprag.query.constraints import printable_evidence
from deeprag.query.contracts import Receipt, Source
from deeprag.query.tasks import VerificationRequest, has_text
from deeprag.retrieval.chunks import Chunk

from .assessment import grounded_citations, visible_lines
from .offline import Packed, Prediction, QuestionInput


@dataclass(frozen=True)
class ClaimCheck:
    claim: str
    kind: str
    detail: str
    refs: tuple[str, ...]
    quotes: tuple[str, ...]


@dataclass(frozen=True)
class Verification:
    status: str
    citation_status: str
    sources: tuple[Source, ...] = ()
    claims: tuple[ClaimCheck, ...] = ()
    receipt: Receipt | None = None
    error: str | None = None

    @property
    def gaps(self) -> tuple[ClaimCheck, ...]:
        return tuple(c for c in self.claims if c.kind != "supported")


def resolve_citations(packed: Packed, refs: list, catalog: Mapping[str, Chunk]) -> tuple[Source, ...]:
    """Resolve the entire citation group against the current retrieval scope, in prompt order."""
    if type(refs) is not list or any(type(ref) is not str for ref in refs):
        raise DataError("BAD_CITATIONS")
    lines = visible_lines(packed)
    cited = set(refs)
    if not cited.issubset(lines):
        raise DataError("UNKNOWN_CITATION")
    sources, originals = [], {}
    for ref, text in lines.items():
        if ref not in cited:
            continue
        row = packed.mapping[ref]
        cid, index = row["chunk_id"], row["sent_id"]
        if cid not in originals:
            chunk = catalog.get(cid)
            if (type(chunk) is not Chunk or chunk.chunk_id != cid
                    or chunk.document_id != row["document_id"] or chunk.document_title != row["title"]
                    or type(chunk.sentence_ids) is not tuple or type(chunk.sentences) is not tuple):
                raise DataError("SOURCE_MISMATCH")
            Chunk.parse(dict(chunk.visible(), sentence_ids=list(chunk.sentence_ids),
                             sentences=list(chunk.sentences)))
            originals[cid] = dict(zip(chunk.sentence_ids, chunk.sentences, strict=True))
        if originals[cid].get(index) != text:
            raise DataError("SOURCE_MISMATCH")
        sources.append(Source(ref, cid, row["document_id"], index, row["title"], text))
    return tuple(sources)


def _evidence(sources: tuple[Source, ...]) -> str:
    """Keep original S numbers and whole sentences. Never fill gaps from uncited context."""
    lines = []
    previous = None
    for source in sources:
        if source.chunk_id != previous:
            lines.append(f"[{source.title}]\n")
            previous = source.chunk_id
        lines.append(f"[{source.ref}] {source.text}\n")
    return "".join(lines)


def _claims(request, rows, lines):
    # A partial transcription could silently drop a qualifier or an unsupported claim.
    answer = request.answer
    checks = []
    offset = 0
    for row in rows:
        claim = row["claim"]
        if len(rows) == 1 and claim == "ALL":
            if not request.allow_all:
                raise DataError("CLAIM_MISMATCH")
            claim = answer
            if not printable_evidence(claim):
                raise DataError("INVALID_STRING_CLAIM_CHARACTER")
        start = answer.find(claim, offset)
        if start == -1 or answer[offset:start].strip():
            raise DataError("CLAIM_MISMATCH")
        offset = start + len(claim)
        refs, quotes = grounded_citations(row, lines)
        checks.append(ClaimCheck(claim, row["finding"], row["detail"], refs, quotes))
    if answer[offset:].strip():
        raise DataError("CLAIM_MISMATCH")
    return tuple(checks)


def _status(claims):
    kinds = {c.kind for c in claims}
    if "conflict" in kinds:
        return "conflict"
    if "contradicted" in kinds:
        return "contradicted"
    if kinds == {"supported"}:
        return "supported"
    if "supported" in kinds or "partial" in kinds:
        return "partial"
    return "chain" if "chain" in kinds else "unsupported"


async def verify(item: QuestionInput, packed: Packed, prediction: Prediction,
                 catalog: Mapping[str, Chunk], tasks) -> Verification:
    """Check one existing prediction. Technical errors never become semantic gaps."""
    if item.sample_id != prediction.sample_id or item.question != packed.request.question:
        return Verification("error", "unchecked", error="QUESTION_MISMATCH")
    if prediction.error:
        state = {"MISSING_CITATIONS": "missing", "BAD_CITATIONS": "malformed",
                 "UNKNOWN_CITATION": "invalid"}.get(prediction.error, "unchecked")
        return Verification("error", state, error=prediction.error)
    answer = prediction.answer
    if not has_text(answer):
        return Verification("error", "unchecked", error="MISSING_ANSWER")
    try:
        answer.encode("utf-8")
    except UnicodeEncodeError:
        return Verification("error", "unchecked", error="BAD_RESPONSE")
    if prediction.citations is None:
        return Verification("error", "missing", error="MISSING_CITATIONS")
    try:
        sources = resolve_citations(packed, prediction.citations, catalog)
    except DataError as exc:
        state = "malformed" if exc.code == "BAD_CITATIONS" else "invalid"
        return Verification("error", state, error=exc.code)
    if answer.strip().casefold() == "noanswer":
        return Verification("no_answer", "valid" if sources else "empty", sources)
    if not sources:
        gap = ClaimCheck(answer, "unsupported", "No cited evidence.", (), ())
        return Verification("unsupported", "empty", claims=(gap,))

    receipt = None
    try:
        lines = {s.ref: s.text for s in sources}
        request = VerificationRequest(item.question, answer, _evidence(sources), tuple(lines))
        result = await tasks.exchange(request)
        receipt = result.receipt
        if result.error:
            return Verification("error", "valid", sources, receipt=receipt, error=result.error)
        checks = _claims(request, result.content["claims"], lines)
    except DataError as exc:
        return Verification("error", "valid", sources, receipt=receipt, error=exc.code)
    return Verification(_status(checks), "valid", sources, checks, receipt)
