"""Controlled single-axis prefix comparisons, never a reranking simulation."""
from statistics import fmean, median

from deeprag.data.contracts import DataError, digest
from deeprag.generation.offline import QuestionInput, pack
from deeprag.retrieval.bm25 import Hit
from deeprag.retrieval.hybrid import Fusion, fuse, ranking

from .evidence import first_hits, visible
from .paired import ratio
from .retrieval import Reference


def settings(config: dict) -> dict:
    base = config["baseline"]
    cells = {"Baseline": (base, base, base)}
    for i, name in enumerate(("BM25", "Dense", "Pool")):
        for n in config["depths"]:
            if n != base:
                axes = [base] * 3
                axes[i] = n
                cells[f"{name}-{n}"] = tuple(axes)
    return cells


def prefixes(bm25: list[Hit], dense: list[Hit], baseline: Fusion, config: dict,
             complete: tuple[bool, bool]) -> dict:
    """Only visible hits enter this step. No qrels, model scores or reference-based pruning."""
    boards = {}
    for key, (b, d, f) in settings(config).items():
        lanes = bm25[:b], dense[:d]
        if any(len(a) < depth and not full for a, depth, full in zip(lanes, (b, d), complete)):
            raise DataError("INSUFFICIENT_PREFIX")
        if key == "Baseline":
            fusion = baseline
        elif key.startswith("Pool-"):
            fusion = Fusion(baseline.union, baseline.union[:f], baseline.contributions)
        else:
            fusion = fuse(*lanes, config["rrf_k"], f)
        pool = [h.chunk_id for h in fusion.pool]
        top = config["top_k"]
        if key.startswith("Pool-") and ranking(fusion.pool[:top]) != ranking(baseline.pool[:top]):
            raise DataError("POOL_PREFIX_DRIFT")
        union = [h.chunk_id for h in fusion.union]
        sizes = list(map(len, lanes))
        if set(union) != {h.chunk_id for hits in lanes for h in hits} or pool != union[:f]:
            raise DataError("WRONG_UNION")
        boards[key] = dict(requested=[b, d, f], actual=sizes + [len(pool)], union=union,
                           pool=pool, ranking_digest=digest(ranking(fusion.pool)),
                           duplicate_rate=ratio(sum(sizes) - len(union), sum(sizes)))
    return boards


def score_depth(boards: dict, catalog: dict, item: QuestionInput, ref: Reference) -> dict:
    rows = {}
    for key, board in boards.items():
        pool = [catalog[k] for k in board["pool"]]
        first = first_hits([catalog[k] for k in board["union"]], ref)
        last = max(first.values()) if first.keys() == ref.sentences else None
        complete = last is not None and last <= len(pool)
        packed = ref.sentences <= visible(pack(item, pool[:10]))
        rows[key] = dict(**board, union_complete=last is not None, pool_complete=complete,
                         union_last=last, last=last if complete else None,
                         cer={str(k): complete and last <= k for k in (3, 5, 10)}, packed=packed)
    return rows


def summarize_depth(rows: list[dict]) -> dict:
    summary = {}
    for key in rows[0]:
        group = [r[key] for r in rows]
        last = [r["last"] for r in group if r["last"] is not None]
        rates = [r["duplicate_rate"] for r in group if r["duplicate_rate"] is not None]
        summary[key] = dict(n=len(rows), requested=group[0]["requested"],
                            short=[sum(r["actual"][i] < r["requested"][i] for r in group)
                                   for i in range(3)],
                            union_size=fmean(len(r["union"]) for r in group),
                            pairs=sum(len(r["pool"]) for r in group),
                            duplicates=fmean(rates) if rates else None,
                            union=sum(r["union_complete"] for r in group), pool=len(last),
                            mean_last=fmean(last) if last else None,
                            median_last=median(last) if last else None,
                            cer=[sum(r["cer"][k] for r in group) for k in ("3", "5", "10")],
                            packed=sum(r["packed"] for r in group))
    return summary
