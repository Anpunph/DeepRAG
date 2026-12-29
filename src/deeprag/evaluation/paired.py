"""Trusted, paired retrieval diagnostics over two independently sealed full rankings."""
import re
from collections import Counter
from statistics import fmean

import numpy as np

from deeprag.data.contracts import DataError, digest
from deeprag.generation.offline import QuestionInput, pack
from deeprag.retrieval.bm25 import tokenize

from .retrieval import Reference, reference, score_queries

GROUPS = ("both", "bm25", "dense", "union_only", "neither")


def ratio(a: int, b: int) -> float | None:
    return a / b if b else None


def complement(gold: set, left: set, right: set) -> dict:
    if not gold:
        raise DataError("NO_REFERENCE")
    a, b = gold & left, gold & right
    category = ("both" if a == b == gold else "bm25" if a == gold else "dense" if b == gold
                else "union_only" if a | b == gold else "neither")
    return {"category": category, "both": len(a & b), "only_bm25": len(a - b),
            "only_dense": len(b - a), "neither": len(gold - a - b), "gold": len(gold),
            "add_dense": sorted(b - a), "add_bm25": sorted(a - b)}


def aggregate(rows: list[dict]) -> dict:
    counts = Counter(r["category"] for r in rows)
    if sum(counts[k] for k in GROUPS) != len(rows):
        raise DataError("DENOMINATOR_MISMATCH")
    result = {"partition": [counts[k] for k in GROUPS], "order": GROUPS,
              "jaccard": fmean(r["jaccard"] for r in rows if r["jaccard"] is not None)
              if any(r["jaccard"] is not None for r in rows) else None,
              "shares": {k: fmean(r[k] / r["gold"] for r in rows)
                         for k in ("both", "only_bm25", "only_dense", "neither")}}
    for channel in ("dense", "bm25"):
        recovered = sum(r["only_" + channel] for r in rows)
        missing = recovered + sum(r["neither"] for r in rows)
        completed = counts[channel] + counts["union_only"]
        incomplete = completed + counts["neither"]
        result[channel] = {"recovered": recovered, "missing": missing,
                           "rate": ratio(recovered, missing), "completed": completed,
                           "incomplete": incomplete, "completion_rate": ratio(completed, incomplete),
                           "short": sum(r["depth"][channel] < r["k"] for r in rows)}
    return result


def _covered(catalog: dict, ids: list) -> set:
    return {(catalog[c].document_id, i) for c in ids for i in catalog[c].sentence_ids}


def _packing(label: dict, catalog: dict, ranking: list, ref: Reference) -> dict:
    item = QuestionInput(label["sample_id"], label["question"])
    packed = pack(item, [catalog[c] for c in ranking[:10]])
    visible = {(r["document_id"], r["sent_id"]) for r in packed.mapping.values()}
    retrieved = _covered(catalog, ranking[:10])
    if not visible <= retrieved:
        raise DataError("PACKING_LEAK")
    kept = visible & ref.sentences
    ranks = {cid: i for i, cid in enumerate(ranking, 1)}
    last = max(ranks[k] for k in ref.chunks) if ref.chunks <= ranks.keys() else None
    return {"last": last, "kept": sorted(kept), "lost": sorted(ref.sentences & retrieved - kept),
            "complete": kept == ref.sentences, "recall": len(kept) / len(ref.sentences),
            "stats": packed.stats, "mapping": packed.mapping}


def _signals(question: str, text: str) -> dict:
    """Case-preserving lexical proxies, never used in the retrieval path."""
    tokens, target = set(tokenize(question)), set(tokenize(text))
    numbers = set(re.findall(r"\b\d+\b", question))
    names = {tuple(tokenize(m)) for m in re.findall(
        r"\b[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)*\b", question)
             if m not in {"What", "When", "Which", "Who", "The", "How", "In", "Are", "Is", "Where"}}
    entities = {x for x in names if len(x) > 1}
    words = " " + " ".join(tokenize(text)) + " "
    return {"tokens": len(tokens & target), "token_total": len(tokens),
            "numbers": len(numbers & target), "number_total": len(numbers),
            "names": sum(" " + " ".join(x) + " " in words for x in names), "name_total": len(names),
            "entities": sum(" " + " ".join(x) + " " in words for x in entities),
            "entity_total": len(entities)}


def _metrics(row: dict) -> dict:
    values = {k: row[k] for k in ("document_mrr", "chunk_mrr")}
    for k, fields in row["at"].items():
        for level in ("document", "chunk"):
            for name in ("recall", "mrr", "ndcg"):
                values[f"{level}_{name}@{k}"] = fields[level][name]
        values["sentence@" + k] = fields["sentence"]
        values["CER@" + k] = float(fields["complete"])
    values.update(packed=float(row["packing"]["complete"]), packed_recall=row["packing"]["recall"],
                  CER50=float(row["complete50"]), sentence50=row["recall50"])
    return values


def bootstrap(pairs: list[dict]) -> dict:
    """Same question indices for every paired delta. Only fixed-denominator means here."""
    a, b = ([_metrics(r[k]) for r in pairs] for k in ("bm25", "dense"))
    return paired_means(a, b)


def paired_means(a: list[dict], b: list[dict]) -> dict:
    """Paired bootstrap for aligned, fixed-denominator metric rows."""
    delta = np.array([[y[k] - x[k] for k in x] for x, y in zip(a, b, strict=True)])
    n = len(a)
    draws = np.random.default_rng(42).integers(n, size=(10000, n))
    summary = {}
    for i, name in enumerate(a[0]):
        means = delta[draws, i].mean(axis=1)
        summary[name] = {"delta": float(delta[:, i].mean()),
                         "ci95": np.percentile(means, [2.5, 97.5]).tolist()}
    return {"n": n, "seed": 42, "replicates": len(draws), "metrics": summary}


def paired(manifest: dict, labels: dict, scopes: dict, e1: list, e2: list,
           versions: dict) -> tuple[dict, list]:
    expected = manifest["participants"]
    for lane in (e1, e2):
        if [item["sample_id"] for item in lane] != expected:
            raise DataError("UNPAIRED_RUN")
        for item in lane:
            ids = [k for k, _ in item["ranking"]]
            if len(ids) != len(set(ids)):
                raise DataError("DUPLICATE_ID")
    dense = {k: dict(v, index_version=versions[k]) for k, v in scopes.items()}
    bm, rows_b = score_queries(expected, labels, scopes, e1)
    dm, rows_d = score_queries(expected, labels, dense, e2)
    pairs = []
    for key, left, right, b, d in zip(expected, e1, e2, rows_b, rows_d, strict=True):
        label = labels[key]
        scope = scopes[label["corpus_version"]]
        catalog = scope["catalog"]
        ref = reference(label, scope["aliases"])
        ranks = {}
        row = {"sample_id": key, "bm25": b, "dense": d, "depths": {}, "relevant": []}
        for name, prediction in (("bm25", left), ("dense", right)):
            ranks[name] = ids = [c for c, _ in prediction["ranking"]] if not prediction["error"] else []
            top = _covered(catalog, ids[:50]) & ref.sentences
            row[name].update(complete50=top == ref.sentences, recall50=len(top) / len(ref.sentences),
                             ranking_digest=digest(prediction["ranking"]),
                             packing=_packing(label, catalog, ids, ref))
        for k in (10, 50):
            first, second = (ranks[name][:k] for name in ("bm25", "dense"))
            union = set(first) | set(second)
            stats = complement(ref.sentences, _covered(catalog, first), _covered(catalog, second))
            stats.update(k=k, depth={"bm25": len(first), "dense": len(second)},
                         jaccard=ratio(len(set(first) & set(second)), len(union)))
            row["depths"][str(k)] = stats
        for c in sorted(ref.chunks):
            positions = {name: ids.index(c) + 1 if c in ids else None for name, ids in ranks.items()}
            row["relevant"].append(dict(chunk=c, **positions,
                                        **_signals(label["question"], catalog[c].text)))
        pairs.append(row)
    for metrics, rows in ((bm, rows_b), (dm, rows_d)):
        ok = sum(r["packing"]["complete"] for r in rows)
        prior = sum(r["at"]["10"]["complete"] for r in rows)
        metrics.update(empty=sum(r["depth"] == 0 for r in rows),
                       complete50=fmean(r["complete50"] for r in rows),
                       recall50=fmean(r["recall50"] for r in rows),
                       packed=ok / len(rows), packed_recall=fmean(r["packing"]["recall"] for r in rows),
                       lost=prior - ok, loss_rate=ratio(prior - ok, prior))
    return {"bm25": bm, "dense": dm, "bootstrap": bootstrap(pairs),
            "depths": {k: aggregate([r["depths"][k] for r in pairs]) for k in ("10", "50")}}, pairs
