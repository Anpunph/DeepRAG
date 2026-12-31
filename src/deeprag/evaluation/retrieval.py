"""Binary relevance over independent full references. No ranking or model calls."""

import math
from collections import Counter
from dataclasses import dataclass
from statistics import fmean

from deeprag.config import SETTINGS
from deeprag.data.contracts import DataError, digest
from deeprag.retrieval.bm25 import tokenize
from deeprag.retrieval.chunks import Chunk, document_id, windows
from deeprag.retrieval.order import SCORE, Parent, validate_order

KS = SETTINGS.evaluation.top_k_values
LEVELS = ("document", "chunk")
OUTCOMES = ("uncovered", "technical_error", "miss", "complete")
Sentence = tuple[str, int]


@dataclass(frozen=True)
class Reference:
    sentences: frozenset[Sentence]
    chunks: frozenset[str]


def original_documents(row: dict, projections: dict) -> dict:
    """Resolve titles only within the question's frozen source projections."""
    originals = {}
    needed = {title for title, _ in row["gold"]["supporting_facts"]}
    for position, projection in enumerate(row["document_ids"]):
        if projection not in projections:
            raise DataError("SOURCE_MISMATCH")
        doc = projections[projection]
        title = doc["document_title"]
        if title not in needed:
            continue
        if title in originals:
            raise DataError("AMBIGUOUS_TITLE")
        originals[title] = dict(position=position, sentences=[s["text"] for s in doc["sentences"]])
    return originals


def resolve_fact(originals: dict, title: str, i: int) -> tuple[str, tuple[str, ...]]:
    doc = originals.get(title)
    if doc is None or type(i) is not int or not 0 <= i < len(doc["sentences"]):
        raise DataError("UNALIGNED_GOLD")
    sentences = tuple(doc["sentences"])
    return document_id(title, sentences), sentences


def reference(row: dict, aliases: dict, overlap: int = SETTINGS.chunking.overlap) -> Reference:
    """Resolve original facts against reference paragraphs before consulting rankings."""
    gold, relevant = set(), set()
    for title, i in row["facts"]:
        key, sentences = resolve_fact(row["originals"], title, i)
        source = {"sample_id": row["sample_id"], "position": row["originals"][title]["position"],
                  "origin": row["origin"],
                  "projection_id": digest({"document_title": title, "sentences": sentences})}
        if source not in aliases.get(key, []):
            raise DataError("SOURCE_MISMATCH")
        gold.add((key, i))
        relevant.update(c.chunk_id for c in windows(title, sentences, overlap=overlap)
                        if i in c.sentence_ids)
    if not gold:
        raise DataError("NO_REFERENCE")
    return Reference(frozenset(gold), frozenset(relevant))


def _rr(order: list[str], relevant: set | frozenset) -> float:
    return next((1 / i for i, key in enumerate(order, 1) if key in relevant), 0.0)


def _ranked(order: list[str], relevant: set | frozenset, k: int) -> dict:
    first = order[:k]
    gains = [1 / math.log2(i + 2) for i in range(k)]
    dcg = sum(gains[i] for i, key in enumerate(first) if key in relevant)
    return {"recall": len(set(first) & relevant) / len(relevant),
            "mrr": _rr(first, relevant), "ndcg": dcg / sum(gains[:len(relevant)]),
            "depth": len(first)}


def evaluate_one(ref: Reference, catalog: dict[str, Chunk], ranking: list[str],
                 error: str | None = None) -> dict:
    if not ref.sentences or not ref.chunks:
        raise DataError("NO_REFERENCE")
    if any(cid not in catalog for cid in ranking):
        raise DataError("OUT_OF_SCOPE")
    ordered = list(dict.fromkeys(ranking)) if not error else []
    docs = list(dict.fromkeys(catalog[cid].document_id for cid in ordered))
    needed = {doc for doc, _ in ref.sentences}
    available = {(c.document_id, i) for c in catalog.values() for i in c.sentence_ids}
    covered = ref.sentences <= available
    result = {"covered": covered, "error": error, "relevant_documents": len(needed),
              "relevant_chunks": len(ref.chunks), "gold_sentences": len(ref.sentences),
              "document_mrr": _rr(docs, needed), "chunk_mrr": _rr(ordered, ref.chunks),
              "depth": len(ordered), "at": {}}
    for k in KS:
        seen = {(catalog[c].document_id, i) for c in ordered[:k] for i in catalog[c].sentence_ids}
        found = ref.sentences & seen
        complete = found == ref.sentences
        outcome = ("uncovered" if not covered else "technical_error" if error
                   else "complete" if complete else "miss")
        result["at"][str(k)] = {
            "document": _ranked(docs, needed, k), "chunk": _ranked(ordered, ref.chunks, k),
            "sentence": len(found) / len(ref.sentences), "complete": complete,
            "outcome": outcome,
        }
    return result


def summarize(rows: list[dict]) -> dict:
    """Macro average. A missing denominator is represented by JSON null."""
    covered = [row for row in rows if row["covered"]]
    n = len(rows)
    result = {"n": n, "covered": len(covered), "coverage": len(covered) / n if n else None,
              "errors": sum(bool(row["error"]) for row in rows), "at": {}}
    for level in LEVELS:
        key = level + "_mrr"
        result[key] = fmean(row[key] for row in rows) if n else None
    for k in map(str, KS):
        all_k = [row["at"][k] for row in rows]
        sub_k = [row["at"][k] for row in covered]
        counts = Counter(x["outcome"] for x in all_k)
        stats = {"counts": {label: counts[label] for label in OUTCOMES}}
        for prefix, subset in [("", all_k), ("conditional_", sub_k)]:
            for field in ("sentence", "complete"):
                stats[prefix + field] = fmean(x[field] for x in subset) if subset else None
            for level in LEVELS:
                stats[prefix + level] = {
                    name: fmean(x[level][name] for x in subset) if subset else None
                    for name in ("recall", "mrr", "ndcg", "depth")}
        if sum(stats["counts"].values()) != n or counts["uncovered"] != n - len(covered):
            raise DataError("DENOMINATOR_MISMATCH")
        if sub_k and not math.isclose(stats["complete"],
                                      result["coverage"] * stats["conditional_complete"]):
            raise DataError("COVERAGE_DECOMPOSITION")
        if not sub_k and any(x["complete"] for x in all_k):
            raise DataError("IMPOSSIBLE_COVERAGE")
        result["at"][k] = stats
    return result


def diagnostics(ref: Reference, catalog: dict[str, Chunk], ids: list[str], text: str) -> dict:
    """Observable, nonexclusive signals at 10, without changing relevance or scores."""
    top = ids[:10]
    need = {key for key, _ in ref.sentences}
    in_top = {catalog[c].document_id for c in top}
    terms = set(tokenize(text))
    absent = ref.chunks - set(top)
    per_doc = Counter(catalog[c].document_id for c in ref.chunks if c in catalog)
    return {
        "no_term_overlap": any(c in catalog and terms.isdisjoint(tokenize(catalog[c].text))
                               for c in absent),
        "below_10": bool(absent.intersection(ids[10:])),
        "multiple_windows": any(n > 1 for n in per_doc.values()),
        "right_document_wrong_window": any(catalog[c].document_id in in_top
                                           for c in absent if c in catalog),
        "partial_chain": bool(need & in_top and need - in_top),
        "other_documents": any(d not in need for d in in_top),
    }


def score_queries(expected: list[str], labels: dict, scopes: dict, predictions: list[dict],
                  *, contract: str = SCORE, parents: dict[str, Parent] | None = None
                  ) -> tuple[dict, list[dict]]:
    if len(set(expected)) != len(expected) or set(labels) != set(expected):
        raise DataError("REFERENCE_MEMBERSHIP")
    by_id = {p["sample_id"]: p for p in predictions}
    if len(by_id) != len(predictions) or by_id.keys() - set(expected):
        raise DataError("PREDICTION_MEMBERSHIP")
    rows = []
    for key in expected:
        label = labels[key]
        version = label["corpus_version"]
        scope = scopes[version]
        catalog = scope["catalog"]
        if label["sample_id"] != key or key not in scope["participants"]:
            raise DataError("SCOPE_MEMBERSHIP")
        ref = reference(label, scope["aliases"])
        prediction = by_id.get(key)
        ids, error = [], "MISSING_RESULT"
        if prediction is not None:
            if (prediction["corpus_version"] != version
                    or prediction["index_version"] != scope["index_version"]):
                raise DataError("WRONG_SCOPE")
            error = prediction["error"]
            ranking = prediction["ranking"]
            if not error or ranking:
                validate_order(ranking, contract, parents.get(key) if parents is not None else None)
            ids = [cid for cid, _ in ranking]
        row = evaluate_one(ref, catalog, ids, error)
        row.update(sample_id=key, signals={})
        if row["at"]["10"]["outcome"] == "miss":
            row["signals"] = diagnostics(ref, catalog, list(dict.fromkeys(ids)), label["question"])
        rows.append(row)
    result = summarize(rows)
    signals = Counter(k for row in rows for k, v in row["signals"].items() if v)
    result["miss_signals_at_10"] = dict(signals)
    return result, rows
