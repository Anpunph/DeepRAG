"""Sentence selection over the already fused top ten. No evaluation inputs."""
from collections import Counter
from dataclasses import dataclass, replace

from deeprag.config import SETTINGS
from deeprag.query.constraints import normalize
from deeprag.retrieval.bm25 import tokenize
from deeprag.retrieval.chunks import Chunk

from . import offline, qwen

POLICY = "coverage-v1"
LOCAL = "coverage-v2"
STOP = set("a an the of for on in at by to is are was were s who what which when where "
           "how did does do and or both".split())


def terms(text):
    return set(tokenize(text)) - STOP


def input_tokens(request):
    return qwen.input_bound(qwen.build_request(request, SETTINGS)) if request.allowed else 0


def fits(request):
    return input_tokens(request) <= SETTINGS.llm.max_input_tokens


def refine(item, hits, baseline, *, subjects=(), binding=None):
    """Keep the E6-v2 selection, regroup split chunks and try local repairs."""
    hits = hits[:SETTINGS.retrieval.top_k]
    budget = baseline.stats["budget"]
    bridge = binding if binding and binding["status"] == "found" else {}
    anchors = {(s["document_id"], s["sent_id"]) for s in bridge.get("sources", ())}
    targets = {normalize(s) for s in subjects}
    if bridge:
        targets.add(normalize(bridge["entity"]))

    def key(ref):
        return ref["document_id"], ref["sent_id"]

    refs = list(baseline.mapping.values())
    kept = {key(r) for r in refs}
    titles = {normalize(r["title"]) for r in refs}
    first = {}
    for r in refs:
        first.setdefault(r["chunk_id"], key(r))
    # Protect every represented chunk's first line, including both hop leaders.
    protected = set(first.values()) | anchors
    tails = [key(r) for r in reversed(refs) if key(r) not in protected
             and normalize(r["title"]) not in targets]
    missing = [r for r in baseline.stats["skipped"] if r["reason"] == "BUDGET"]

    def priority(r):
        if key(r) in anchors:
            return 0
        if r["sent_id"] == 0 and normalize(r["title"]) in targets - titles:
            return 1
        return 2

    def render(wanted):
        groups = []
        for c in hits:
            pairs = [(i, text) for i, text in zip(c.sentence_ids, c.sentences, strict=True)
                     if (c.document_id, i) in wanted]
            if pairs:
                ids, texts = zip(*pairs)
                groups.append(replace(c, sentence_ids=ids, sentences=texts))
        packed = offline.pack(item, groups, budget=budget, fits=fits)
        return packed if len(packed.mapping) == len(wanted) else None

    result = baseline
    while missing:
        ref = min(missing, key=priority)
        missing.remove(ref)
        wanted = kept | {key(ref)}
        candidate = render(wanted)
        if candidate is None and priority(ref) < 2:
            for tail in tails:
                candidate = render(wanted - {tail})
                if candidate is not None:
                    wanted.remove(tail)
                    tails = []
                    break
        if candidate is not None:
            kept, result = wanted, candidate
            titles.add(normalize(ref["title"]))
    if result is baseline:
        return baseline
    skipped = [r for r in baseline.stats["skipped"] if key(r) not in kept]
    skipped.extend(dict(r, reason="LOCAL_SWAP") for r in refs if key(r) not in kept)
    result.stats.update(policy=LOCAL, retrieved=baseline.stats["retrieved"], skipped=skipped)
    return result


@dataclass
class _Sentence:
    line: Chunk
    ref: dict
    anchor: bool
    focus: str | int
    hop: int
    relevance: float
    words: set[str]
    uncovered: set[str]
    overlap: float = 0.0


def govern(item: offline.QuestionInput, hits: list[Chunk], queries: list[str], origins: dict,
           *, subjects=(), binding=None, budget=SETTINGS.context.budget, without=None) -> offline.Packed:
    """Allocate the next whole line to an underserved query or named target."""
    ranked = hits[:SETTINGS.retrieval.top_k]
    asked = terms(item.question)
    questions = [terms(q) for q in queries]
    bridge = binding if binding and binding["status"] == "found" else {}
    sources = {(s["document_id"], s["sent_id"]) for s in bridge.get("sources", ())}
    targets = {normalize(s) for s in subjects}
    if bridge:
        targets.add(normalize(bridge["entity"]))

    pending, skipped, seen = [], [], set()
    for rank, chunk in enumerate(ranked, 1):
        title = normalize(chunk.document_title)
        names = terms(title)
        for i, text in zip(chunk.sentence_ids, chunk.sentences, strict=True):
            key = chunk.document_id, i
            if key in seen:
                continue
            seen.add(key)
            ref = dict(document_id=key[0], sent_id=i, title=chunk.document_title,
                       chunk_id=chunk.chunk_id)
            if not text.strip():
                skipped.append(dict(ref, reason="EMPTY"))
                continue
            words = terms(text)
            # Shared hits do not automatically satisfy both hops.
            def affinity(origin):
                query = questions[origin["hop"] - 1]
                return len(query & (words | names)) + 2 / origin["rank"]

            best = max(origins[chunk.chunk_id], key=affinity)
            hop = best["hop"]
            focus = title if title in targets else hop
            attributes = (set() if without == "attributes" else
                          words & ((asked | questions[hop - 1]) - names))
            relevance = (4 / rank + affinity(best) + 2 * (title in targets)
                         + len(attributes) + (i == 0))
            line = replace(chunk, sentences=(text,), sentence_ids=(i,))
            pending.append(_Sentence(line, ref, key in sources, focus, hop, relevance,
                                     words, attributes))

    groups, decisions = [], []
    spent = Counter()
    packed = offline.pack(item, [], budget=budget)

    allowance = max(1, budget / max(1, len(questions), len(targets)))

    def priority(row):
        # Soft discount keeps near duplicates with different dates or entities eligible.
        gain = row.relevance + len(row.uncovered)
        share = 1 if without == "share" else 1 + spent[row.focus] / allowance
        discount = 1 if without == "similarity" else 1 - 0.8 * row.overlap
        return row.anchor, gain * discount / share

    fingerprints = set()
    while pending:
        row = max(pending, key=priority)
        pending.remove(row)
        line = row.line
        fingerprint = line.document_id, normalize(line.sentences[0])
        if fingerprint in fingerprints and not row.anchor:
            skipped.append(dict(row.ref, reason="DUPLICATE"))
            continue
        # Reuse the frozen renderer, including heading sharing and S10 marker growth.
        trial = groups + [line]
        if groups and groups[-1].chunk_id == line.chunk_id:
            last = groups[-1]
            trial = groups[:-1] + [replace(last, sentences=last.sentences + line.sentences,
                                            sentence_ids=last.sentence_ids + line.sentence_ids)]
        candidate = offline.pack(item, trial, top_k=len(trial), budget=budget)
        if candidate.stats["skipped"] or not fits(candidate.request):
            reason = "BUDGET" if candidate.stats["skipped"] else "TOKEN_BOUND"
            skipped.append(dict(row.ref, reason=reason))
            continue
        cost = candidate.stats["used"] - packed.stats["used"]
        spent[row.focus] += cost
        # Identical attributes for different subjects can both be necessary.
        for other in pending:
            if other.focus == row.focus:
                other.uncovered.difference_update(row.uncovered)
                similarity = len(other.words & row.words) / max(1, len(other.words | row.words))
                other.overlap = max(other.overlap, similarity)
        fingerprints.add(fingerprint)
        decisions.append(dict(ref=candidate.request.allowed[-1], hop=row.hop,
                              bridge=row.anchor, cost=cost))
        groups, packed = trial, candidate

    packed.stats.update(policy=POLICY, retrieved=[c.chunk_id for c in ranked], skipped=skipped,
                        allocation=decisions, input_bound=input_tokens(packed.request))
    return packed
