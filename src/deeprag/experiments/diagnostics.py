"""P2-06/07. Trusted, offline, publish-once analysis of previously sealed rankings."""
import argparse
import json
import os
from collections import Counter
from statistics import fmean, median

from deeprag.config import B03_ROOT
from deeprag.data.contracts import DataError, digest, outside_repo
from deeprag.data.corpus import PROTOCOLS, SIZES
from deeprag.evaluation import depth, lexical
from deeprag.evaluation.evidence import Board, Stages, diagnose, sentence_map, summarize
from deeprag.evaluation.hybrid import LANES, transition
from deeprag.evaluation.index import Measurements, SearchResult, compare_index
from deeprag.evaluation.paired import ratio
from deeprag.evaluation.retrieval import reference
from deeprag.generation.offline import QuestionInput, pack
from deeprag.retrieval.dense import sha

from .benchmark import distribution
from .dense_eval import RANKS, SCORES, _receipt
from .dense_inputs import SOURCE, read_sealed
from .diagnostic_sources import identity, load_sources
from .hybrid_inputs import METRICS, _lane, verify_sources
from .hybrid_score import _check_replay
from .ledger import publish
from .retrieval import _encode, load_run

OUTPUT = B03_ROOT / "runs" / "p206-diagnostics-v1"


def _rankings(c, result: dict, b: dict, d: dict, catalog: dict) -> Stages:
    if (b["sample_id"] != d["sample_id"] or b["sample_id"] != c.sample or
            b["corpus_version"] != c.scope or d["corpus_version"] != c.scope
            or b["ranking"][:50] != c.trace["bm25"]["ranking"]
            or d["ranking"][:50] != c.trace["dense"]["ranking"]
            or b["error"] or d["error"] or len(d["ranking"]) != len(catalog)
            or result["id"] != c.key or result["input"] != digest(c.trace)):
        raise DataError("INVALID_FROZEN_INPUT")
    boards = dict(E1=Board(c.sample, c.scope, b["ranking"], True),
                  E2=Board(c.sample, c.scope, d["ranking"], True),
                  E3=Board(c.sample, c.scope, c.trace["pool"]["ranking"], False),
                  E4=Board(c.sample, c.scope, result["e4"]["ranking"], False))
    return Stages(QuestionInput(c.sample, c.query), c.scope, catalog, boards,
                  [h.chunk_id for h in c.fusion.union], c.fusion.parent())


def _verify_pair(stages: Stages, prior: dict, row: dict) -> None:
    for lane, board in stages.boards.items():
        old, new = prior[lane], row["lanes"][lane]
        if (digest(board.rows[:50]) != old["ranking_digest"] or new["top"] != old["at"]["10"]["complete"]
                or new["packed"] != old["packing"]["complete"]
                or new["packing_digest"] != digest([old["packing"]["stats"], old["packing"]["mapping"]])):
            raise DataError("HISTORICAL_DRIFT")


def _terms(stages: Stages, lex: lexical.Lexicon, ref, texts: dict) -> tuple:
    wanted = lexical.targets(stages.question.question, [texts[k] for k in sorted(ref.sentences)], lex)
    metrics, relevant, top_ids = {}, {}, {}
    for lane, board in stages.boards.items():
        top_ids[lane] = [k for k, _ in board.rows[:10]]
        hits = [stages.catalog[k] for k in top_ids[lane]]
        blocks = lexical.packed_blocks(stages.catalog, pack(stages.question, hits))
        metrics[lane] = dict(top=lexical.coverage(wanted, [c.text for c in hits]),
                             packed=lexical.coverage(wanted, blocks))
    for cid in sorted(ref.chunks):
        if cid not in stages.catalog:
            continue
        chunk = stages.catalog[cid]
        category = lexical.match_type(wanted["query"], chunk, lex)
        positions = {}
        for lane, board in stages.boards.items():
            pos = next(((i, v) for i, (k, v) in enumerate(board.rows, 1) if k == cid), None)
            same_doc = any(stages.catalog[k].document_id == chunk.document_id for k in top_ids[lane])
            positions[lane] = dict(position=pos, top=cid in top_ids[lane], same_doc=same_doc)
        relevant[cid] = dict(category=category, document=chunk.document_id, positions=positions)
    return metrics, relevant, top_ids, {k: lex.idf.get(k) for k in sorted(wanted["query"])}


def _flat(cfg: dict, dense: dict, scope: dict, ref) -> dict:
    key = digest([dense["index_version"], dense["corpus_version"], dense["query"]])
    eligible = {cid: {(c.document_id, i) for i in c.sentence_ids}
                for cid, c in scope["catalog"].items()}
    exact = SearchResult(key, dense["ranking"])
    comparisons = {}
    for k in cfg["index_k"]:
        direct = dense["trace"]["direct"][str(k)]
        # Only equal scores can swap under ID tie breaking, never change membership.
        ranked = sorted(direct["raw"], key=lambda x: (-x[1], x[0]))
        m = Measurements(k, 1024, eligible, ref.sentences, {}, latency_ms=direct["ns"] / 1e6)
        comparisons[str(k)] = compare_index(exact, SearchResult(key, ranked), m)
    return comparisons


def _pair_cases(rows: list[dict]) -> dict:
    paired = {}
    for old, new in (("E2", "E3"), ("E3", "E4"), ("E2", "E4")):
        changes = transition(*([r["lanes"][k]["top"] for r in rows] for k in (old, new)))
        for r in rows:
            left, right = r["lanes"][old], r["lanes"][new]
            if left["top"] != right["top"]:
                r.setdefault("changes", {})[new + "-" + old] = dict(
                    improved=right["top"], last=[left["last"], right["last"]],
                    changed_chunks=[cid for cid, info in r["relevant"].items()
                                    if info["positions"][old]["top"] != info["positions"][new]["top"]])
        paired[new + "-" + old] = changes
    return paired


def _summary(rows: list[dict], cfg: dict) -> dict:
    report = summarize(rows)
    report["paired"] = _pair_cases(rows)
    report["terms"] = {lane: {stage: lexical.aggregate([r["terms"][lane][stage] for r in rows])
                              for stage in ("top", "packed")} for lane in LANES}
    report["failures"] = {k: dict(Counter(r["lanes"][k]["cause"] for r in rows)) for k in ("E3", "E4")}
    report["matches"] = {}
    for category in ("none", "weak", "other"):
        blocks = [b for r in rows for b in r["relevant"].values() if b["category"] == category]
        report["matches"][category] = dict(n=len(blocks), missed={
            k: sum(not b["positions"][k]["top"] for b in blocks) for k in LANES})
    audits = [r["lanes"]["E4"]["audit"] for r in rows if "audit" in r["lanes"]["E4"]]
    budgets = [x["minimum"] for x in audits if x["minimum"] is not None]
    report["budget"] = dict(distribution(budgets), median=median(budgets) if budgets else None,
                            infeasible=len(audits) - len(budgets),
                            costs={k: fmean(a["costs"][k] for a in audits) for k in audits[0]["costs"]}
                            if audits else {})
    report["flat"] = {}
    for k in map(str, cfg["index_k"]):
        comparisons = [r["flat"][k] for r in rows]
        known = [r["neighbor_recall"] for r in comparisons if r["neighbor_recall"] is not None]
        report["flat"][k] = dict(neighbor_recall=fmean(known) if known else None, valid=len(known),
                                 ties=sum(r["boundary_tie"] for r in comparisons),
                                 evidence=fmean(r["candidate"]["evidence_recall"] for r in comparisons),
                                 cer=fmean(r["candidate"]["complete"] for r in comparisons))
    return report


def _group(name: str, pairs: list, prior: list, manifest: dict, cfg: dict) -> tuple:
    part, protocol = name.split("/")
    meta, labels, scopes, bm25, _ = load_run(SOURCE, part, protocol)
    expected = meta["participants"]
    if (len(expected) != SIZES[part] or len(set(expected)) != len(expected)
            or [c.sample for c, _ in pairs] != expected or [r["sample_id"] for r in prior] != expected
            or [b["sample_id"] for b in bm25] != expected or set(labels) != set(expected)):
        raise DataError("MISSING_OR_UNPAIRED_SAMPLE")
    dense, dictionaries, texts = {}, {}, {}
    for key, scope in scopes.items():
        file = key + ".json"
        data = read_sealed(RANKS, file, manifest["files"][file])
        for r in data["rows"]:
            if r["sample_id"] in dense or r["sample_id"] not in scope["participants"]:
                raise DataError("DUPLICATE_OR_UNBOUND")
            dense[r["sample_id"]] = r
        dictionaries[key] = lexical.lexicon(scope["catalog"], meta["scopes"][key]["idf_digest"])
        texts[key] = sentence_map(list(scope["catalog"].values()))
    if set(dense) != set(expected):
        raise DataError("MISSING_DENSE")
    rows = []
    for (c, result), b, old in zip(pairs, bm25, prior, strict=True):
        scope, d = scopes[c.scope], dense[c.sample]
        catalog = scope["catalog"]
        stages = _rankings(c, result, b, d, catalog)
        # RRF prefixes are determined entirely by the visible frozen orders.
        boards = None
        if name == cfg["depth_scope"]:
            boards = depth.prefixes(_lane(b, scope, max(cfg["depths"])), _lane(d, scope, max(cfg["depths"])),
                                    c.fusion, cfg, (True, True))
        label = labels[c.sample]
        if label["corpus_version"] != c.scope or label["question"] != c.query:
            raise DataError("WRONG_LABEL_SCOPE")
        ref = reference(label, scope["aliases"])
        row = diagnose(stages, ref)
        _verify_pair(stages, old, row)
        row["terms"], row["relevant"], row["top_ids"], row["idf"] = _terms(
            stages, dictionaries[c.scope], ref, texts[c.scope])
        row["flat"] = _flat(cfg, d, scope, ref)
        if boards:
            row["depths"] = depth.score_depth(boards, catalog, stages.question, ref)
            base = row["depths"]["Baseline"]
            if (base["ranking_digest"] != old["E3"]["ranking_digest"]
                    or base["packed"] != row["lanes"]["E3"]["packed"]
                    or any(base["cer"][k] != old["E3"]["at"][k]["complete"] for k in base["cer"])):
                raise DataError("BASELINE_DRIFT")
        rows.append(row)
    return rows, len(scopes)


def _cross_protocol(local: list, shared: list) -> dict:
    counts = Counter()
    for a, b in zip(local, shared, strict=True):
        if a["sample"] != b["sample"] or a["relevant"].keys() != b["relevant"].keys():
            raise DataError("UNPAIRED_PROTOCOL")
        b["competition"] = {}
        for lane in LANES:
            extra = sorted(set(b["top_ids"][lane]) - set(a["top_ids"][lane]))
            missed = [cid for cid in a["relevant"] if a["relevant"][cid]["positions"][lane]["top"]
                      and not b["relevant"][cid]["positions"][lane]["top"]]
            b["competition"][lane] = dict(entered_top10=extra, displaced=missed)
            counts[lane] += len(missed)
    return dict(counts)


def score(replay: bool) -> dict:
    source = identity()
    if outside_repo(OUTPUT) != OUTPUT or source["config"]["version"] != OUTPUT.name:
        raise DataError("WRONG_TARGET")
    if not replay and OUTPUT.exists():
        raise DataError("PUBLICATION_CONFLICT")
    data, archive, history, prior, manifest = load_sources()
    dense = read_sealed(SCORES, "metrics.json", METRICS)
    cfg = source["config"]
    files, groups, checked = {}, {}, 0
    for part in SIZES:
        by_protocol = {}
        for protocol in PROTOCOLS:
            name = part + "/" + protocol
            pairs = [(c, output) for c, output in data if (c.partition, c.protocol) == (part, protocol)]
            rows, n = _group(name, pairs, archive[name], manifest, cfg)
            checked += n
            by_protocol[protocol] = rows
            summary = _summary(rows, cfg)
            summary["retrieval"] = {k: history[name][k]["at"] for k in LANES}
            summary["historical_performance"] = dict(first=dense[name]["performance"],
                                                      rerank=history[name]["performance"])
            if name == cfg["depth_scope"]:
                summary["depths"] = depth.summarize_depth([r["depths"] for r in rows])
            groups[name] = summary
            files[name + "/paired.jsonl"] = rows
            files[name + "/packing.jsonl"] = [dict(sample=r["sample"], **r["lanes"]["E4"]["audit"])
                                             for r in rows if "audit" in r["lanes"]["E4"]]
        groups[part + "/Pooled"]["displaced"] = _cross_protocol(by_protocol["Distractor"], by_protocol["Pooled"])
    _, receipt = _receipt()
    source["history"] = {"vector_tokens": sum(r["tokens"] for r in receipt["events"]),
                         "vector_attempts": len(receipt["events"]), "rerank": prior["calls"],
                         "idf_verified": checked}
    files.update({"metrics.json": groups, "source.json": source})
    files["checksums.json"] = {k: sha(_encode(k, v)) for k, v in files.items()}
    verify_sources()
    if identity() != {k: v for k, v in source.items() if k != "history"}:
        raise DataError("CHANGED_INPUT")
    if replay:
        _check_replay(OUTPUT, files)
    else:
        publish(OUTPUT, files)
    return dict(n=len(data), idf=checked, matches=digest(files["checksums.json"]), replay=replay, calls=0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["score", "replay"])
    os.umask(0o077)
    args = parser.parse_args()
    try:
        print(json.dumps(score(args.action == "replay")))
    except DataError as exc:
        print(exc.code)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
