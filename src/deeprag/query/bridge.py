"""Local S numbers belong to one immutable first-hop projection."""

import re
from collections.abc import Sequence

from deeprag.config import SETTINGS
from deeprag.data.contracts import DataError
from deeprag.generation.offline import QuestionInput, pack
from deeprag.retrieval.chunks import Chunk

from .constraints import bridge_role, contains, normalize, safe, verb_forms
from .contracts import BindingResult, Plan, QueryContext, Receipt, Source, Window
from .tasks import BridgeRequest


def printable_evidence(value: str) -> bool:
    """Allow the frozen corpus's NBSP and left-to-right mark without editing evidence."""
    return value.replace("\u00a0", " ").replace("\u200e", " ").isprintable()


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
        if (not printable_evidence(title) or re.search(r"\[S\d+\]", title)
                or titles.setdefault(chunk.document_id, title) != title):
            raise DataError("INVALID_TITLE")
        for i, text in zip(chunk.sentence_ids, chunk.sentences, strict=True):
            key = chunk.document_id, i
            if (sentences.setdefault(key, text) != text or not printable_evidence(text)
                    or re.search(r"\[S\d+\]", text)):
                raise DataError("INVALID_SENTENCE")
    packed = pack(QuestionInput(plan.identity, query), chunks)
    sources = tuple(Source(ref, **row, text=sentences[row["document_id"], row["sent_id"]])
                    for ref, row in packed.mapping.items())
    return Window(plan.identity, context.scope, context.strategy, query,
                  packed.request.context, sources)


def bridge_request(plan: Plan, window: Window) -> BridgeRequest:
    if (plan.kind != "bridge" or plan.error or len(plan.subjects) != 1 or not plan.receipt.settled
            or window.plan_id != plan.identity or not window.scope or not window.strategy):
        raise DataError("WRONG_WINDOW")
    # Verify the visible projection even if a caller supplied a reconstructed window.
    lines = []
    seen = set()
    chunks = {}
    for i, source in enumerate(window.sources, 1):
        key = source.document_id, source.sent_id
        if (source.ref != f"S{i}" or key in seen or not source.text.strip()
                or not printable_evidence(source.title) or not printable_evidence(source.text)):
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
    return BridgeRequest(plan.question, plan.subjects[0], window.query, plan.relation,
                         window.context, window.identity)


_PRONOUN = re.compile(r"^(he|she|it|his|her|its|their|they)\b")


def _usable(source: Source) -> bool:
    return (safe(source.text) and safe(source.title)
            and not re.search(r"\b(not|never|no|possibly|rumou?r|reportedly|denied)\b|n['’]t\b",
                              normalize(source.text)))


def _supports(source: Source, entity: str, known: str, relation: str, role: str | None) -> bool:
    """The model judges meaning. Require visible arguments and reject explicit contradictions."""
    title, text = normalize(source.title), normalize(source.text)
    name, subject = normalize(entity), normalize(known)
    if name == subject or not (contains(source.text, entity) or source.title == entity):
        return False
    before, _, after = text.partition(name)
    if before.endswith((" and ", " or ")) or after.startswith((" and ", " or ")):
        return False
    if not contains(text, subject):
        if title == subject:
            if not _PRONOUN.match(text):
                return False
        else:
            # "Name (qualifier)" identifies "Name qualifier" only with an explicit subject.
            stem, _, qualifier = title.partition(" (")
            if (not stem or not qualifier.endswith(")") or not qualifier[:-1].isalnum()
                    or subject != f"{stem} {qualifier[:-1]}" or stem == name
                    or not text.startswith((stem + " is ", stem + " was "))):
                return False
            known = stem
        if re.search(r"\b(?:and|or) (?:he|she|they)\b", text):
            return False
    observed = bridge_role(text, known, relation)
    if role and observed and observed != role:
        return False
    if bridge_role(text, entity, relation) == "nominal":
        return False
    if forms := verb_forms(relation):
        if not role:
            return False
        if any(contains(text, form) for form in forms):
            return observed == role
    # Reject an explicit assignment to a different person, not incidental mentions.
    label = normalize(relation).removesuffix(" of")
    if observed == "nominal":
        if title == name:
            return True
        sides = re.split(r"\b(?:is|was|became)\b", text, maxsplit=1)
        if len(sides) == 2:
            argument = sides[1] if contains(sides[0], label) else sides[0]
            return argument.split(",")[0].split("(")[0].strip(" .!?") == name
        return "," in text
    if contains(text, label) and contains(text, subject):
        # A literal link must fall between the arguments and touch the second.
        # Keep the stricter assignment check above for explicit nominal roles.
        if role == "nominal":
            return False
        predicate = re.escape(normalize(relation))
        for left, right in ((subject, name), (name, subject)):
            link = re.search(rf"(?<!\w){predicate} (?:the )?{re.escape(right)}(?!\w)", text)
            if link and contains(text[:link.start()], left):
                return True
        return False
    if role == "nominal" and not contains(text, label):
        # "Role of X" needs more than generic attribution ("by Y"). Preserve
        # alternate nominal wording and direct subject-verb-object statements.
        if any(contains(text, form) for form in
               (f"of {subject}", f"{subject}'s", f"{subject}’s")):
            return True
    elif contains(text, label) or re.search(r"\b(is|was|are|were|has|had|of|by)\b|['’]s\b", text):
        return True
    predicate, _, tail = after.partition(subject)
    return not before and len(predicate.split()) == 1 and not tail.strip(" .!?")


def resolve(plan: Plan, window: Window, receipt: Receipt, data: dict) -> BindingResult:
    request = bridge_request(plan, window)
    candidates, status = data["candidates"], data["status"]

    def reject(reason: str, state: str = "missing") -> BindingResult:
        return BindingResult(window.identity, state, reason, receipt)

    if (status == "missing") != (not candidates):
        return reject("INCONSISTENT_STATUS")
    if not candidates:
        return reject("MISSING")
    known, = plan.subjects
    role = bridge_role(plan.question, known, request.relation)
    query_role = bridge_role(window.query, known, request.relation)
    if role and query_role and query_role != role:
        return reject("REVERSED_ROLE")
    by_ref = {s.ref: s for s in window.sources}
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
            linked.setdefault(entity, set()).add(source)
    if status == "ambiguous" or len(linked) != 1:
        return reject("AMBIGUOUS", "ambiguous")
    entity, = linked
    sources = tuple(s for s in window.sources if s in linked[entity])
    if not all(_usable(s) for s in sources):
        return reject("UNSUPPORTED_ENTITY")
    direct = {s for s in sources if _supports(s, entity, known, request.relation, role)}
    subject = normalize(known)
    for source in sources:
        if source in direct:
            continue
        # An earlier subject introduction can ground a cited pronoun. It must not
        # substitute for a direct link, conceal a competing link or cross articles.
        if (source.sent_id != 0 or normalize(source.title) != subject
                or not re.match(rf"{re.escape(subject)}(?!\w)", normalize(source.text))
                or contains(source.text, entity)
                or not any(s.document_id == source.document_id and s.sent_id > source.sent_id
                           and _PRONOUN.match(normalize(s.text)) for s in direct)):
            return reject("UNSUPPORTED_ENTITY")
    for source in window.sources:
        if source in direct:
            continue
        text = normalize(source.text)
        observed = bridge_role(text, known, request.relation)
        if not observed:
            continue
        same = contains(text, normalize(entity)) or source.title == entity
        if (same and role and observed != role) or (
                not same and observed == role and re.search(r"\b(is|was)\b", text)):
            return reject("CONFLICT", "ambiguous")
    return BindingResult(window.identity, "found", "SUPPORTED_SPAN", receipt, entity,
                         request.relation, sources)
