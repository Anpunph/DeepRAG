"""Local S numbers belong to one immutable first-hop projection."""

import re
from collections.abc import Sequence

from deeprag.config import SETTINGS
from deeprag.data.contracts import DataError, digest
from deeprag.generation.offline import QuestionInput, pack
from deeprag.retrieval.chunks import Chunk

from .constraints import bridge_role, contains, normalize, safe, verb_forms
from .contracts import BindingResult, Plan, QueryContext, Receipt, Source, Window
from .tasks import BridgeRequest


def _relation(plan: Plan) -> str:
    return next(a.text for a in plan.assigned(plan.steps[0]) if a.type == "relation")


def pack_window(context: QueryContext, query: str, hits: Sequence[Chunk]) -> Window:
    """Package caller-supplied, scope-checked visible chunks. Never perform retrieval."""
    plan = context.plan
    chunks = list(hits[:SETTINGS.retrieval.top_k])
    sentences = {}
    titles = {}
    seen = set()
    for chunk in chunks:
        if (type(chunk) is not Chunk or type(chunk.sentence_ids) is not tuple
                or type(chunk.sentences) is not tuple):
            raise DataError("INVALID_WINDOW")
        Chunk.parse(dict(chunk.visible(), sentence_ids=list(chunk.sentence_ids),
                         sentences=list(chunk.sentences)))
        if chunk.chunk_id in seen:
            raise DataError("DUPLICATE_CHUNK")
        seen.add(chunk.chunk_id)
        title = chunk.document_title
        if (not title.isprintable() or re.search(r"\[S\d+\]", title)
                or titles.setdefault(chunk.document_id, title) != title):
            raise DataError("INVALID_TITLE")
        for i, text in zip(chunk.sentence_ids, chunk.sentences, strict=True):
            key = chunk.document_id, i
            if (sentences.setdefault(key, text) != text or not text.isprintable()
                    or re.search(r"\[S\d+\]", text)):
                raise DataError("INVALID_SENTENCE")
    packed = pack(QuestionInput(plan.identity, query), chunks)
    sources = tuple(Source(ref, **row, text=sentences[row["document_id"], row["sent_id"]])
                    for ref, row in packed.mapping.items())
    return Window(plan.identity, context.scope, context.strategy, query,
                  packed.request.context, sources)


def bridge_request(plan: Plan, window: Window) -> BridgeRequest:
    if (plan.kind != "bridge" or plan.error or not plan.receipt.settled
            or window.plan_id != plan.identity or not window.scope or not window.strategy):
        raise DataError("WRONG_WINDOW")
    # Verify the visible projection even if a caller supplied a reconstructed window.
    lines = []
    seen = set()
    chunks = {}
    for i, source in enumerate(window.sources, 1):
        key = source.document_id, source.sent_id
        if (source.ref != f"S{i}" or key in seen or not source.text.strip()
                or not source.title.isprintable() or not source.text.isprintable()):
            raise DataError("WRONG_WINDOW")
        seen.add(key)
        parent = source.document_id, source.title
        if source.chunk_id not in chunks:
            lines.append(f"[{source.title}]\n")
            chunks[source.chunk_id] = parent
        if chunks[source.chunk_id] != parent or len(chunks) > SETTINGS.retrieval.top_k:
            raise DataError("WRONG_WINDOW")
        lines.append(f"[{source.ref}] {source.text}\n")
    if "".join(lines) != window.context or len(window.context) > SETTINGS.context.budget:
        raise DataError("WRONG_WINDOW")
    # Include the namespace outside the original 1,200-codepoint evidence rendering.
    prefix = "B" + digest(["bridge-refs", window.identity])[:16] + "."
    return BridgeRequest(window.query, _relation(plan), window.context, prefix)


def _supports(source: Source, entity: str, known: str, relation: str, role: str) -> bool:
    """Require a local affirmative lexical link. Co-occurrence alone is insufficient."""
    title, text = source.title, source.text
    if not (contains(text, entity) or contains(title, entity)):
        return False
    sentence = normalize(text)
    if (not safe(text) or not safe(title)
            or re.search(r"\b(not|never|no|alleged|possibly|rumou?rs?|rumou?red|denied|"
                         r"neither|disputed|may|might|reportedly|claimed)\b|n['’]t\b", sentence)):
        return False
    # Exact relation and object must participate in the same local assertion.
    # Decline coordination, name ambiguity and unsupported paraphrases.
    subject = normalize(known)
    name, target = re.escape(normalize(entity)), re.escape(subject)
    if name == target:
        return False
    if forms := verb_forms(relation):
        _, past, participle = forms
        if role not in ("agent", "patient") or any(contains(normalize(entity), w) for w in forms):
            return False
        agent, patient = (name, target) if role == "agent" else (target, name)
        active = rf"{agent} {past} {patient}"
        passive = rf"{patient} (?:is|was) {participle} by {agent}"
        return bool(re.fullmatch(rf"(?:{active}|{passive})[.!]?", sentence))

    # A nominal role requires a possessive, of-phrase or an explicit title context.
    noun = normalize(relation)
    if role != "nominal":
        return False
    copula = r"(?:is|was|became)"
    role_target = rf"(?:{noun} of {target}|{target}['’]s {noun})"
    patterns = [
        rf"{name}(?:,| {copula})? (?:the |an? )?{role_target}",
        rf"(?:the )?{role_target}(?: {copula}|:|,)? {name}",
    ]
    if normalize(title) == normalize(entity):
        patterns.append(rf"(?:(?:he|she|it) {copula} )?(?:the |an? )?{role_target}")
    if normalize(title) == subject:
        patterns.extend([rf"(?:its |the )?{noun}(?: {copula}|:)? {name}",
                         rf"{name} {copula} (?:its|the) {noun}"])
    return any(re.fullmatch(pattern + r"[.!]?", sentence) for pattern in patterns)


def resolve(plan: Plan, window: Window, receipt: Receipt, data: dict) -> BindingResult:
    request = bridge_request(plan, window)
    candidates, status = data["candidates"], data["status"]

    def reject(reason: str, state: str = "missing") -> BindingResult:
        return BindingResult(window.identity, state, reason, receipt)

    if (status == "missing") != (not candidates):
        return reject("INCONSISTENT_STATUS")
    if not candidates:
        return reject("MISSING")
    subjects = tuple(a.text for a in plan.assigned(plan.steps[0]) if a.type == "entity")
    if len(subjects) != 1:
        return reject("UNRESOLVED_ROLE")
    known, = subjects
    role = bridge_role(plan.question, known, request.relation)
    if role is None or bridge_role(window.query, known, request.relation) != role:
        return reject("UNRESOLVED_ROLE")
    by_ref = {request.prefix + s.ref: s for s in window.sources}
    linked = {}
    for item in candidates:
        entity = item["entity"]
        if not safe(entity) or entity != entity.strip() or not any(c.isalnum() for c in entity):
            return reject("UNSAFE_ENTITY")
        if re.search(r"\b(?:and|or|aka|versus)\b|[;&/]", entity, re.I):
            return reject("MULTIPLE_NAMES", "ambiguous")
        if item["relation"] != request.relation:
            return reject("WRONG_RELATION")
        for ref in item["refs"]:
            source = by_ref.get(ref)
            if not source:
                return reject("UNKNOWN_REF")
            if not _supports(source, entity, known, request.relation, role):
                return reject("UNSUPPORTED_ENTITY")
            linked.setdefault((source.document_id, entity), set()).add(source)
    if status == "ambiguous" or len(linked) != 1:
        return reject("AMBIGUOUS", "ambiguous")
    (document, entity), = linked
    # Fail closed even if the model omitted a competing same-name mention or fact.
    predicates = verb_forms(request.relation) or (normalize(request.relation),)
    for source in window.sources:
        text = normalize(source.title + " " + source.text)
        if source.document_id != document and contains(text, normalize(entity)):
            return reject("HOMONYM", "ambiguous")
        if (any(contains(normalize(source.text), word) for word in predicates)
                and contains(text, normalize(known))
                and not _supports(source, entity, known, request.relation, role)):
            return reject("CONFLICT", "ambiguous")
    sources = tuple(s for s in window.sources if s in linked[document, entity])
    return BindingResult(window.identity, "found", "SUPPORTED_SPAN", receipt, entity,
                         request.relation, sources)
