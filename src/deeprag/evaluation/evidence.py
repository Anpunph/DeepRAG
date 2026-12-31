"""Trusted post-ranking diagnostics. The renderer has no access to the reference."""
from dataclasses import dataclass
from statistics import fmean

from deeprag.data.contracts import DataError, digest
from deeprag.data.visible import _validate
from deeprag.generation.offline import PACKING, Packed, QuestionInput, pack
from deeprag.retrieval.chunks import Chunk
from deeprag.retrieval.order import RERANK, Parent, validate_order

from .hotpot import _resolve
from .hybrid import LANES, tier
from .paired import ratio
from .retrieval import Reference, original_documents, resolve_fact

EDGES = (("bm25", "union"), ("dense", "union"), ("union", "pool"),
         ("pool", "E3"), ("pool", "E4"), ("E3", "packed3"), ("E4", "packed4"))
TIERS = ("1-3", "4-5", "6-10", ">10", "no_match", "unknown", "corpus", "technical")


@dataclass(frozen=True)
class Board:
    sample: str
    scope: str
    rows: list
    exhaustive: bool
    error: str | None = None


@dataclass(frozen=True)
class Stages:
    question: QuestionInput
    scope: str
    catalog: dict[str, Chunk]
    boards: dict[str, Board]
    union: list[str]
    parent: Parent


def sentence_map(chunks: list[Chunk]) -> dict:
    texts = {}
    for c in chunks:
        for i, text in zip(c.sentence_ids, c.sentences, strict=True):
            key = c.document_id, i
            if texts.setdefault(key, text) != text:
                raise DataError("CONFLICTING_SENTENCE")
    return texts


def bind_sources(rows: list[dict], documents: list[dict]) -> list[dict]:
    """Join frozen A03 projection IDs to A04 document versions, never to the hit list."""
    projections = {}
    for doc in documents:
        _validate(doc, "documents")
        projections[doc["document_id"]] = doc

    result = []
    for row in rows:
        originals = original_documents(row, projections)
        support = []
        for title, i in row["gold"]["supporting_facts"]:
            version, texts = resolve_fact(originals, title, i)
            support.append((version, i, texts[i]))
        result.append(dict(row, support=support))
    return result


def support_keys(row: dict, texts: dict) -> set:
    if not row.get("support"):
        raise DataError("NO_REFERENCE")
    gold = {(doc, i): text for doc, i, text in row["support"]}
    if any(texts[k] != gold[k] for k in gold.keys() & texts.keys()):
        raise DataError("SOURCE_MISMATCH")
    return set(gold)


def mapped_keys(mapping: dict, catalog: dict) -> set:
    if any(_resolve(r, catalog) is None for r in mapping.values()):
        raise DataError("UNMAPPED_EVIDENCE")
    return {(r["document_id"], r["sent_id"]) for r in mapping.values()}


def first_hits(chunks: list[Chunk], reference: Reference) -> dict:
    result = {}
    for rank, c in enumerate(chunks, 1):
        for i in c.sentence_ids:
            key = c.document_id, i
            if key in reference.sentences:
                result.setdefault(key, rank)
        if len(result) == len(reference.sentences):
            break
    return result


def visible(packed: Packed) -> set:
    return {(v["document_id"], v["sent_id"]) for v in packed.mapping.values()}


def minimum_budget(item: QuestionInput, chunks: list[Chunk], ref: Reference) -> int | None:
    """Every integer from an unavoidable body-only lower bound, including below 1,200."""
    texts = sentence_map(chunks)
    if any(not texts.get(s, "").strip() for s in ref.sentences):
        return None
    floor = sum(len(texts[s]) for s in ref.sentences)
    ceiling = pack(item, chunks, budget=2**63 - 1).stats["used"]
    for budget in range(floor, ceiling + 1):
        if ref.sentences <= visible(pack(item, chunks, budget=budget)):
            return budget
    raise DataError("INFEASIBLE_VISIBLE_EVIDENCE")


def packing_audit(item: QuestionInput, chunks: list[Chunk], ref: Reference, packed: Packed) -> dict:
    """Independently account for every rendered code point and check against pack()."""
    seen, accepted, lines, facts = set(), set(), [], []
    costs = dict(gold=0, other=0, title=0, markers=0, delimiters=0, format=0)
    used = 0
    budget = packed.stats["budget"]
    reasons = {(r["document_id"], r["sent_id"]): r["reason"] for r in packed.stats["skipped"]}
    for rank, c in enumerate(chunks, 1):
        heading = f"[{c.document_title}]\n"
        for pos, (i, text) in enumerate(zip(c.sentence_ids, c.sentences, strict=True)):
            key = c.document_id, i
            if key in seen:
                continue
            seen.add(key)
            token = f"S{len(accepted) + 1}"
            line = f"{heading}[{token}] {text}\n"
            left = budget - used
            reason = "EMPTY" if not text.strip() else "BUDGET" if len(line) > left else None
            if reason != reasons.get(key):
                raise DataError("SKIP_DRIFT")
            gold = key in ref.sentences
            if gold:
                facts.append(dict(sentence=key, chunk=c.chunk_id, rank=rank, position=pos,
                                  body=len(text), required=len(line), remaining=left, skip=reason))
            if reason:
                continue
            accepted.add(key)
            lines.append(line)
            used += len(line)
            costs["gold" if gold else "other"] += len(text)
            costs["title"] += len(c.document_title) if heading else 0
            costs["markers"] += len(token) + 2
            costs["delimiters"] += 1 + bool(heading)
            costs["format"] += 1 + 2 * bool(heading)
            heading = ""
    if (accepted != visible(packed) or sum(costs.values()) != used
            or "".join(lines) != packed.request.context or used != packed.stats["used"]):
        raise DataError("PACKING_DRIFT")
    minimum = minimum_budget(item, chunks, ref)
    return dict(facts=facts, costs=costs, used=used, minimum=minimum,
                gap=None if minimum is None else minimum - budget)


def edge(left: set, right: set, gold: set, subset: bool) -> dict:
    new, kept, lost = right - left, left & right, left - right
    if (subset and new) or not (left | right) <= gold or kept | lost != left or kept | new != right:
        raise DataError("EVIDENCE_CONSERVATION")
    return dict(added=sorted(new), kept=sorted(kept), lost=sorted(lost),
                counts=[len(new), len(kept), len(lost)], retention=ratio(len(kept), len(left)),
                gain=left != gold == right, loss=left == gold != right)


def _orders(s: Stages) -> dict:
    if set(s.boards) != set(LANES):
        raise DataError("MISSING_LANE")
    orders = {}
    for lane, b in s.boards.items():
        if (b.sample != s.question.sample_id or b.scope != s.scope or b.error and b.rows):
            raise DataError("UNPAIRED_BOARD")
        ids = [k for k, _ in b.rows]
        if len(ids) != len(set(ids)) or any(k not in s.catalog or s.catalog[k].chunk_id != k for k in ids):
            raise DataError("INVALID_CANDIDATES")
        if not b.error:
            if lane == "E4":
                validate_order(b.rows, RERANK, s.parent)
            else:
                validate_order(b.rows)
        orders[lane] = ids
    if not any(b.error for b in s.boards.values()):
        union = set(orders["E1"][:50]) | set(orders["E2"][:50])
        if (len(s.union) != len(union) or set(s.union) != union or s.union[:50] != orders["E3"]
                or digest(s.boards["E3"].rows) != s.parent.checksum):
            raise DataError("UNPAIRED_POOL")
    return orders


def diagnose(stages: Stages, reference: Reference) -> dict:
    s, gold = stages, set(reference.sentences)
    if not gold:
        raise DataError("NO_REFERENCE")
    orders = _orders(s)
    corpus = sentence_map(list(s.catalog.values()))
    missing = gold - corpus.keys()
    errors = {k: b.error for k, b in s.boards.items() if b.error}
    if errors and set(errors) != {"E4"}:
        # Do not treat the surviving lane as a substitute for a failed input.
        return dict(sample=s.question.sample_id, errors=errors, cause="technical")
    found, sizes, lanes = {}, {}, {}
    for lane, ids in orders.items():
        board = s.boards[lane]
        chunks = [s.catalog[k] for k in ids]
        first = first_hits(chunks, reference)
        last = max(first.values()) if first.keys() == gold else None
        top = {k for k, r in first.items() if r <= 10}
        packed = pack(s.question, chunks[:10])
        kept = gold & visible(packed)
        if not kept <= top:
            raise DataError("INVALID_PACKING")
        band = "technical" if board.error else "corpus" if missing else tier(last, board.exhaustive)
        row = dict(last=last, tier=band, hits=sorted(first.items()), top=top == gold,
                   packed=kept == gold, depth=len(ids), exhaustive=board.exhaustive,
                   packing_digest=digest([packed.stats, packed.mapping]))
        if lane == "E4" and row["top"] and not row["packed"]:
            row["audit"] = packing_audit(s.question, chunks[:10], reference, packed)
        lanes[lane] = row
        if lane in ("E1", "E2"):
            name = "bm25" if lane == "E1" else "dense"
            found[name], sizes[name] = {k for k, r in first.items() if r <= 50}, min(len(ids), 50)
        else:
            name = "packed" + lane[-1]
            found[lane], sizes[lane] = top, min(len(ids), 10)
            found[name], sizes[name] = kept, len(packed.mapping)
    found["union"] = found["bm25"] | found["dense"]
    found["pool"] = gold & sentence_map([s.catalog[k] for k in orders["E3"]]).keys()
    sizes.update(union=len(s.union), pool=len(orders["E3"]))
    nodes = {k: dict(hits=sorted(v), recall=len(v) / len(gold), complete=v == gold,
                     size=sizes[k]) for k, v in found.items()}
    edges = {a + "-" + b: edge(found[a], found[b], gold, b != "union") for a, b in EDGES}
    for lane in ("E3", "E4"):
        lanes[lane]["cause"] = ("technical" if lane in errors else "corpus" if missing else
                                "recall" if found["union"] != gold else
                                "cut" if found["pool"] != gold else
                                "order" if found[lane] != gold else
                                "pack" if not lanes[lane]["packed"] else "complete")
    return dict(sample=s.question.sample_id, scope=s.scope, errors=errors, nodes=nodes,
                edges=edges, lanes=lanes, missing=sorted(missing))


def summarize(rows: list[dict]) -> dict:
    if not rows or len({r["sample"] for r in rows}) != len(rows):
        raise DataError("INVALID_DENOMINATOR")
    if any("nodes" not in r for r in rows):
        raise DataError("INCOMPLETE_CHANNELS")
    nodes, edges, strata = {}, {}, {}
    for k in rows[0]["nodes"]:
        group = [r["nodes"][k] for r in rows]
        nodes[k] = dict(complete=sum(r["complete"] for r in group), recall=fmean(r["recall"] for r in group),
                        size=fmean(r["size"] for r in group))
    for a, b in EDGES:
        k = a + "-" + b
        group = [r["edges"][k] for r in rows]
        valid = [r["retention"] for r in group if r["retention"] is not None]
        lost = sum(r["loss"] for r in group)
        edges[k] = dict(counts=list(map(sum, zip(*(r["counts"] for r in group), strict=True))),
                        improved=sum(r["gain"] for r in group), degraded=lost,
                        retention=fmean(valid) if valid else None, valid=len(valid),
                        loss_rate=ratio(lost, nodes[a]["complete"]))
    for lane in LANES:
        strata[lane] = {}
        for band in TIERS:
            subset = [r["lanes"][lane] for r in rows if r["lanes"][lane]["tier"] == band]
            top, packed = (sum(r[k] for r in subset) for k in ("top", "packed"))
            strata[lane][band] = dict(n=len(subset), top=ratio(top, len(subset)),
                                      packed=ratio(packed, len(subset)), loss_rate=ratio(top - packed, top))
    return dict(n=len(rows), nodes=nodes, edges=edges, strata=strata)
