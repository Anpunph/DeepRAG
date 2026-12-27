"""Paired retrieval-only comparisons. Every lane is scored on at most 50 chunks."""
from collections import Counter
from statistics import fmean

from deeprag.data.contracts import DataError, digest
from deeprag.retrieval.order import RERANK, SCORE

from .paired import _covered, _packing, bootstrap, ratio
from .retrieval import reference, score_queries

LANES = ("E1", "E2", "E3", "E4")
COMPARISONS = (("E2", "E1"), ("E3", "E1"), ("E3", "E2"), ("E4", "E3"), ("E4", "E2"))


def transition(before: list[bool], after: list[bool]) -> dict:
    gains = sum(b and not a for a, b in zip(before, after, strict=True))
    losses = sum(a and not b for a, b in zip(before, after, strict=True))
    return dict(before=sum(before), after=sum(after), improved=gains, degraded=losses,
                net=gains - losses, loss_rate=ratio(losses, sum(before)))


def tier(last: int | None, exhaustive: bool) -> str:
    if last is None:
        return "no_match" if exhaustive else "unknown"
    return "1-3" if last <= 3 else "4-5" if last <= 5 else "6-10" if last <= 10 else ">10"


def _top(row: dict) -> bool:
    return row["at"]["10"]["complete"]


def _packed(row: dict) -> bool:
    return row["packing"]["complete"]


def _summary(metrics: dict, rows: list) -> None:
    top = sum(map(_top, rows))
    kept = sum(map(_packed, rows))
    strata = {}
    for group in ("1-3", "4-5", "6-10", ">10", "unknown", "no_match"):
        members = [r for r in rows if r["tier"] == group]
        strata[group] = {"n": len(members), "packed": ratio(sum(map(_packed, members)), len(members))}
    metrics.update(complete50=fmean(r["complete50"] for r in rows),
                   recall50=fmean(r["recall50"] for r in rows),
                   packed=kept / len(rows), packed_recall=fmean(r["packing"]["recall"] for r in rows),
                   lost=top - kept, loss_rate=ratio(top - kept, top), tiers=strata,
                   empty=sum(not r["depth"] for r in rows), undispatched=0,
                   short_docs={k: sum(r["at"][k]["document"]["depth"] < int(k) for r in rows)
                               for k in metrics["at"]})
    for field in ("document_mrr", "chunk_mrr"):
        del metrics[field]


def _deltas(pairs: list, new: str, base: str) -> dict:
    out = bootstrap([{"bm25": r[base], "dense": r[new]} for r in pairs])
    for field in ("document_mrr", "chunk_mrr"):
        del out["metrics"][field]
    for name, complete in (("top10", _top), ("packed", _packed)):
        out[name] = transition([complete(r[base]) for r in pairs], [complete(r[new]) for r in pairs])
    # R is comparable only where all required evidence is located on both lists.
    changes = [a - b for r in pairs for a, b in [(r[base]["packing"]["last"],
               r[new]["packing"]["last"])] if a is not None and b is not None]
    out["last"] = dict(comparable=len(changes), earlier=sum(d > 0 for d in changes),
                       later=sum(d < 0 for d in changes), mean_gain=fmean(changes) if changes else None)
    return out


def compare(expected: list, labels: dict, scopes: dict, batch: list, history: dict) -> tuple[dict, list]:
    """The ordered, verified (Case, full reranking) pairs are the only prediction input."""
    if [c.sample for c, _ in batch] != expected or not expected:
        raise DataError("UNPAIRED_RESULT")
    parents = {c.sample: c.fusion.parent() for c, _ in batch}
    pairs, refs, stages = [], [], []
    for c, output in batch:
        trace = c.trace
        ref = reference(labels[c.sample], scopes[c.scope]["aliases"])
        catalog = scopes[c.scope]["catalog"]
        union = _covered(catalog, [k for k, _ in trace["union"]["ranking"]]) & ref.sentences
        pairs.append(dict(sample_id=c.sample, scope=c.scope, parent=digest(trace["pool"]),
                          union_complete=union == ref.sentences, union_hits=sorted(union),
                          union_recall=len(union) / len(ref.sentences), union_size=len(c.fusion.union)))
        refs.append(ref)
        stages.append(dict(E1=trace["bm25"], E2=trace["dense"], E3=trace["pool"], E4=output["e4"]))
    summary = {}
    for lane in LANES:
        predictions, bindings = [], {}
        for (c, _), stage in zip(batch, stages, strict=True):
            b, d = c.trace["indexes"]
            version = {"E1": b, "E2": d}.get(lane, digest([lane, b, d, c.fusion.pool[0].index_version]))
            if bindings.setdefault(c.scope, version) != version:
                raise DataError("INCONSISTENT_INDEX")
            predictions.append(dict(sample_id=c.sample, index_version=version, corpus_version=c.scope,
                                    ranking=stage[lane]["ranking"], error=None))
        bound = {k: dict(s, index_version=bindings[k]) for k, s in scopes.items()}
        metrics, rows = score_queries(expected, labels, bound, predictions,
                                      contract=RERANK if lane == "E4" else SCORE,
                                      parents=parents if lane == "E4" else None)
        for pair, ref, stage, pred, row in zip(pairs, refs, stages, predictions, rows, strict=True):
            catalog = scopes[pair["scope"]]["catalog"]
            ids = [k for k, _ in pred["ranking"]]
            hits = _covered(catalog, ids) & ref.sentences
            packing = _packing(labels[pair["sample_id"]], catalog, ids, ref)
            full = lane in ("E1", "E2") and stage[lane]["exhaustive"]
            row.update(complete50=hits == ref.sentences, recall50=len(hits) / len(ref.sentences),
                       packing=packing, tier=tier(packing["last"], full), hits=sorted(hits),
                       hits10=sorted(_covered(catalog, ids[:10]) & ref.sentences),
                       ranking_digest=digest(pred["ranking"]))
            if row["complete50"] != (packing["last"] is not None) or _packed(row) and not _top(row):
                raise DataError("COVERAGE_INCONSISTENT")
            pair[lane] = row
        _summary(metrics, rows)
        if lane in ("E1", "E2"):
            # A saved chunk prefix can have fewer distinct documents than a full ranking.
            original = history["bm25" if lane == "E1" else "dense"]
            for k, point in metrics["at"].items():
                for field, value in point.items():
                    if field.endswith("document") and metrics["short_docs"][k]:
                        continue
                    if original["at"][k][field] != value:
                        raise DataError("HISTORICAL_METRIC_DRIFT")
            for field in ("n", "coverage", "complete50", "recall50", "packed", "packed_recall", "lost"):
                if metrics[field] != original[field]:
                    raise DataError("HISTORICAL_METRIC_DRIFT")
                metrics[field] = original[field]
        summary[lane] = metrics
    for r in pairs:
        f = r["E3"]["hits"]
        if f != r["E4"]["hits"] or not set(f) <= set(r["union_hits"]):
            raise DataError("POOL_COVERAGE_MISMATCH")
        r["cut"] = sorted(set(r["union_hits"]) - set(f))
        for lane in ("E3", "E4"):
            row = r[lane]
            row["first_loss"] = ("corpus" if not row["covered"] else
                                 "union" if not r["union_complete"] else
                                 "cut" if not row["complete50"] else
                                 "order" if not _top(row) else
                                 "pack" if not _packed(row) else "complete")
    summary["union"] = dict(recall=fmean(r["union_recall"] for r in pairs),
                            size=fmean(r["union_size"] for r in pairs),
                            lost_sentences=sum(len(r["cut"]) for r in pairs),
                            **transition([r["union_complete"] for r in pairs],
                                         [r["E3"]["complete50"] for r in pairs]))
    summary["complement"] = history["depths"]
    summary["sources"] = {lane: dict(Counter(r[lane]["first_loss"] for r in pairs))
                          for lane in ("E3", "E4")}
    only = [r for r in pairs if _top(r["E1"]) and not _top(r["E2"])]
    summary["bm25_only"] = dict(n=len(only), pool=sum(r["E3"]["complete50"] for r in only),
                                **{lane: sum(_top(r[lane]) for r in only) for lane in ("E3", "E4")})
    summary["paired"] = {new + "-" + base: _deltas(pairs, new, base) for new, base in COMPARISONS}
    for r in pairs:
        for lane in LANES:
            for field in ("document_mrr", "chunk_mrr"):
                del r[lane][field]
    return summary, pairs
