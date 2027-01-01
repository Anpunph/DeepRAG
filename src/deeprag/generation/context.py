"""Sentence selection over the already fused top ten. No evaluation inputs."""
import re
from collections import Counter
from dataclasses import dataclass, replace

from deeprag.config import SETTINGS
from deeprag.data.contracts import DataError, canonical
from deeprag.query.bridge import _PRONOUN
from deeprag.query.constraints import contains, normalize, verb_forms
from deeprag.retrieval.bm25 import tokenize
from deeprag.retrieval.chunks import Chunk

from . import offline, qwen

POLICY = "coverage-v1"
LOCAL = "coverage-v2"
ELIGIBILITY = "coverage-v2-eligibility"
STOP = set("a an the of for on in at by to is are was were s who what which when where "
           "how did does do and or both".split())


def terms(text):
    return set(tokenize(text)) - STOP


def input_tokens(request):
    return qwen.input_bound(qwen.build_request(request, SETTINGS)) if request.allowed else 0


def fits(request):
    return input_tokens(request) <= SETTINGS.llm.max_input_tokens


def grouped_cost(hits, request, bound):
    """Exact costs for regrouped whole lines. JSON string bytes add without the two quotes."""
    def cost(text):
        return len(text), len(canonical(text)) - 2

    if not request.allowed:
        request = offline.GenerationRequest(request.question, "[S1] x\n", ("S1",))
        bound = input_tokens(request)
    fixed = bound - cost(request.context)[1]
    headers, bodies, owner = {}, {}, {}
    for chunk in hits:
        headers[chunk.chunk_id] = cost(f"[{chunk.document_title}]\n")
        for i, text in zip(chunk.sentence_ids, chunk.sentences, strict=True):
            key = chunk.document_id, i
            owner.setdefault(key, chunk.chunk_id)
            bodies[key] = cost(text)
    # Markers depend only on the number of visible sentences, including S9 -> S10.
    markers = [(0, fixed)]
    for n in range(1, len(bodies) + 1):
        chars, wire = cost(f"[S{n}] \n")
        markers.append((markers[-1][0] + chars, markers[-1][1] + wire))

    def usage(keys):
        if not keys:
            return 0, 0
        chars, wire = markers[len(keys)]
        for k in keys:
            chars += bodies[k][0]
            wire += bodies[k][1]
        for cid in {owner[k] for k in keys}:
            chars += headers[cid][0]
            wire += headers[cid][1]
        return chars, wire

    return usage


def _clues(question, queries, targets, hits):
    """Bind a cue locally to a named subject or an implicit subject at the start."""
    def words(text):
        return [(verb_forms(w) or (w,))[0] for w in tokenize(text) if w not in STOP]

    asked = {q: set(words(q)) for q in {normalize(q) for q in (question, *queries)}}
    names = targets
    if not names:
        titles = {normalize(c.document_title) for c in hits}
        names = {t for t in titles if terms(t) and any(contains(q, t) for q in asked)}
    vocabulary = set().union(*asked.values())
    entities = set().union(*(words(name) for name in names))
    needs = {}
    for name in names:
        related = [tokens for q, tokens in asked.items() if contains(q, name)]
        focus = set().union(*related) if related else asked[normalize(question)]
        needs[name] = focus - entities

    clues = {}
    for c in hits:
        title = normalize(c.document_title)
        for i, text in zip(c.sentence_ids, c.sentences, strict=True):
            body = normalize(text)
            tokens = words(body)
            # Unscoped terms can prevent a loss, but cannot qualify a candidate.
            signals = {("", w) for w in tokens if w in vocabulary}
            for name, wanted in needs.items():
                for m in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", body):
                    adjacent = words(body[:m.start()])[-1:] + words(body[m.end():])[:1]
                    signals.update((name, w) for w in adjacent if w in wanted)
            # Only inherit the title for a leading cue, never past another subject.
            start = 1 if _PRONOUN.match(body) else 0
            if title in needs and start < len(tokens):
                first = tokens[start]
                if first in needs[title] and not any(n and w == first for n, w in signals):
                    signals.add((title, first))
            clues[c.document_id, i] = signals
    return clues


def refine(item, hits, baseline, *, subjects=(), binding=None, diagnostics=None,
           eligibility_queries=None):
    """Keep the E6-v2 selection, regroup split chunks and try local repairs."""
    missing = [r for r in baseline.stats["skipped"] if r["reason"] == "BUDGET"]
    if not missing and diagnostics is None:
        return baseline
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
    # Protect every represented chunk's first line, including both hop leaders.
    seen, protected = set(), {}
    for r in refs:
        reasons = []
        if r["chunk_id"] not in seen:
            reasons.append("first")
            seen.add(r["chunk_id"])
        if key(r) in anchors:
            reasons.append("bridge")
        if normalize(r["title"]) in targets:
            reasons.append("target")
        protected[key(r)] = reasons
    tails = [key(r) for r in reversed(refs) if not protected[key(r)]]
    bound = input_tokens(baseline.request)
    if diagnostics is not None:
        diagnostics.update(protected=protected, trials={}, bound=bound)
    if not missing:
        return baseline
    usage = grouped_cost(hits, baseline.request, bound)
    expand = eligibility_queries is not None
    if expand:
        clues = _clues(item.question, eligibility_queries, targets, hits)
        covered = Counter(s for k in kept for s in clues[k])

    def gain(k):
        return sum(1 for s in clues[k] if s[0] and not covered[s]) if expand else 0

    def priority(r):
        if key(r) in anchors:
            return 0
        if r["sent_id"] == 0 and normalize(r["title"]) in targets - titles:
            return 1
        return 2

    def limit(keys):
        chars, tokens = usage(keys)
        if chars > budget:
            return "BUDGET"
        if tokens > SETTINGS.llm.max_input_tokens:
            return "TOKEN_BOUND"
        return None

    if diagnostics is not None:
        # A bridge repair can make a previously absent target title visible.
        initial_eligible = {key(r) for r in missing if priority(r) < 2 or gain(key(r))}
    original = kept
    swapped = False
    while missing:
        ref = min(missing, key=priority)
        missing.remove(ref)
        wanted = kept | {key(ref)}
        kind = priority(ref)
        direct = limit(wanted)
        extra = gain(key(ref)) if kind == 2 else 0
        risk_skips = 0
        attempts = []
        if direct is None:
            outcome = "added"
        elif kind == 2 and not extra:
            outcome = "ineligible"
        elif swapped:
            outcome = "swap_used"
        elif not tails:
            outcome = "no_tail"
        else:
            outcome = "no_fit"
            for tail in tails:
                if extra and any(covered[s] == 1 for s in clues[tail] - clues[key(ref)]):
                    risk_skips += 1
                    continue
                blocked = limit(wanted - {tail})
                attempts.append((tail, blocked))
                if blocked is None:
                    wanted.remove(tail)
                    if expand:
                        covered.subtract(clues[tail])
                    swapped = True
                    outcome = "swapped"
                    break
            if not attempts:
                outcome = "risk"
        if diagnostics is not None:
            diagnostics["trials"][key(ref)] = dict(
                kind=("bridge", "target", "ordinary")[kind], initial_eligible=key(ref) in initial_eligible,
                direct=direct, attempts=attempts, outcome=outcome)
            if expand:
                diagnostics["trials"][key(ref)].update(new_clues=extra, risk_skips=risk_skips)
        if outcome in ("added", "swapped"):
            if expand:
                covered.update(clues[key(ref)])
            kept = wanted
            titles.add(normalize(ref["title"]))
    if kept == original:
        return baseline
    # Only materialize the final selection. All prefix costs are monotone.
    groups = []
    for c in hits:
        pairs = [(i, text) for i, text in zip(c.sentence_ids, c.sentences, strict=True)
                 if (c.document_id, i) in kept]
        if pairs:
            ids, texts = zip(*pairs)
            groups.append(replace(c, sentence_ids=ids, sentences=texts))
    result = offline.pack(item, groups, budget=budget)
    actual = result.stats["used"], input_tokens(result.request)
    if len(result.mapping) != len(kept) or actual != usage(kept):
        raise DataError("PACKING_DRIFT")
    if diagnostics is not None:
        diagnostics["new_bound"] = actual[1]
    skipped = [r for r in baseline.stats["skipped"] if key(r) not in kept]
    skipped.extend(dict(r, reason="LOCAL_SWAP") for r in refs if key(r) not in kept)
    result.stats.update(policy=ELIGIBILITY if expand else LOCAL,
                        retrieved=baseline.stats["retrieved"], skipped=skipped)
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
