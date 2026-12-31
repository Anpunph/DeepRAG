"""Offline Development replay of sealed E6-v2 rankings. No retrieval or QA."""
import argparse
import json
from collections import Counter
from dataclasses import asdict
from statistics import mean

from deeprag.config import B03_ROOT, SETTINGS
from deeprag.data.contracts import DataError, digest, outside_repo
from deeprag.generation import context, offline
from deeprag.query.constraints import normalize
from deeprag.retrieval.chunks import Chunk

from .e6_pair import BATCHES, WORK, _development_refs

FACTORS = ("share", "attributes", "similarity")


def replay(result):
    """Reproduce the historical render before comparing the same ranked candidates."""
    item = offline.QuestionInput(**result["trial"]["item"])
    traces = result["traces"]
    ranking = result["ranking"]
    chunks = {cid: row for t in traces for cid, row in t["chunks"].items()}
    hits = [Chunk.parse(chunks[k]) for k in ranking["order"][:SETTINGS.retrieval.top_k]]
    leaders = tuple(t["reranked"][0][0] for t in traces if t["reranked"])
    old = offline.pack(item, hits, fits=context.fits,
                       leaders=leaders if len(set(leaders)) > 1 else ())
    if digest(asdict(old)) != digest(result["packed"]):
        raise DataError("HISTORICAL_PACK_DRIFT")
    plan = result.get("plan") or {}
    hints = dict(subjects=plan.get("subjects", ()) if not plan.get("error") else (),
                 binding=result.get("binding"))
    queries = [t["query"] for t in traces]
    variants = {factor: context.govern(item, hits, queries, ranking["origins"],
                                       without=factor, **hints) for factor in (None, *FACTORS)}
    return hits, old, context.refine(item, hits, old, **hints), variants


def measure(hits, old, new, variants, traces, reference):
    gold = set(map(tuple, reference["gold"]["supporting_facts"]))
    if not gold:
        raise DataError("NO_REFERENCE")
    texts = {(c.document_title, i): text for c in hits
             for i, text in zip(c.sentence_ids, c.sentences, strict=True)}
    ranks = {(c.document_title, i): rank for rank, c in enumerate(hits, 1)
             for i in c.sentence_ids}
    found = gold & texts.keys()
    pools = []
    for trace in traces:
        ids = {cid for cid, _ in trace["reranked"][:10]}
        pools.append(found & {(c.document_title, i) for c in hits if c.chunk_id in ids
                              for i in c.sentence_ids})
    # Only count distinct contributions, never credit a shared hit twice.
    unique = [pools[0] - pools[1], pools[1] - pools[0]] if len(pools) == 2 else []

    def visible_keys(packed):
        return {(r["title"], r["sent_id"]) for r in packed.mapping.values()}

    def metrics(packed):
        visible = visible_keys(packed)
        kept = gold.intersection(visible)
        reasons = {(s["title"], s["sent_id"]): s["reason"] for s in packed.stats["skipped"]}
        if not kept <= found or not found - kept <= reasons.keys():
            raise DataError("EVIDENCE_CONSERVATION")
        used = packed.stats["used"]
        body = sum(len(texts[k]) for k in visible)
        markers = sum(len(token) + 4 for token in packed.mapping)
        headings = used - body - markers
        repeated = headings - sum(len(t) + 3 for t in {t for t, _ in visible})
        bound = context.input_tokens(packed.request)
        if used > SETTINGS.context.budget or bound > SETTINGS.llm.max_input_tokens:
            raise DataError("OVER_BUDGET")
        return dict(complete=kept == gold, retained=len(kept), facts=sorted(kept),
                    lost=[dict(fact=k, reason=reasons[k]) for k in sorted(found - kept)],
                    recall=len(kept) / len(gold),
                    retention=len(kept) / len(found) if found else None,
                    omissions=dict(Counter(reasons[k] for k in found - kept)),
                    across=all(u & kept for u in unique) if unique and all(unique) else None,
                    per_hop=[len(p & kept) for p in pools],
                    duplicates=len(visible) - len({normalize(texts[k]) for k in visible}),
                    body=body, repeated_headers=repeated,
                    lines=len(visible), used=used, input_bound=bound)

    v1 = variants[None]
    added = visible_keys(v1) - visible_keys(old)
    lost = gold & (visible_keys(old) - visible_keys(v1))
    return dict(gold=len(gold), top=len(found), outside=len(gold - found),
                per_hop=[len(p) for p in pools],
                historical=metrics(old), v1=metrics(v1), simulated=metrics(new),
                later_rank=any(ranks[a] > ranks[b] for a in added for b in lost),
                without={k: gold <= visible_keys(variants[k]) for k in FACTORS},
                changed=visible_keys(old) != visible_keys(new),
                mapping=new.mapping, skipped=new.stats["skipped"])


def batch_rows(data, batch, refs):
    protocol, arm = BATCHES[batch]
    ids = [r["sample_id"] for r in refs]
    if (data["comparison"] != arm or data["mode"] != "online" or data["ids"] != ids
            or len(set(ids)) != len(ids)):
        raise DataError("INVALID_COHORT")
    samples = {}
    for sample in data["samples"]:
        trial = sample["trial"]
        if trial["arm"] != arm:
            continue
        scope = trial["scope"]
        sid = trial["item"]["sample_id"]
        if (scope["split"] != "Development" or scope["protocol"] != protocol
                or sid in samples or sid not in ids):
            raise DataError("INVALID_COMPARISON")
        samples[sid] = sample

    rows = []
    for sid, ref in zip(ids, refs, strict=True):
        row = dict(sample_id=sid)
        sample = samples.get(sid)
        result = sample and sample["result"]
        if sample and sample["error"]:
            row.update(unavailable="historical_failure")
        elif (not result or not result.get("packed") or not result.get("ranking")
              or not result.get("traces")):
            row.update(unavailable="missing_path")
        else:
            if result["trial"] != sample["trial"]:
                raise DataError("TRIAL_DRIFT")
            row.update(measure(*replay(result), result["traces"], ref))
        rows.append(row)
    return rows


def summarize(rows):
    pairs = [r for r in rows if "unavailable" not in r]
    missing = Counter(r["unavailable"] for r in rows if "unavailable" in r)
    losses = [r for r in pairs if r["top"] == r["gold"] and not r["historical"]["complete"]]
    complete = [r for r in pairs if r["historical"]["complete"]]

    def arm(name):
        values = [r[name] for r in pairs]
        retained = [v["retention"] for v in values if v["retention"] is not None]
        across = [v["across"] for v in values if v["across"] is not None]
        count = sum(v["complete"] for v in values)
        reasons = Counter()
        for v in values:
            reasons.update(v["omissions"])
        return dict(complete=count, fixed_rate=count / len(rows),
                    paired_rate=count / len(values) if values else None,
                    recall=sum(v["recall"] for v in values) / len(rows),
                    retention=mean(retained) if retained else None, retention_n=len(retained),
                    across=sum(across), across_n=len(across), omissions=dict(reasons),
                    duplicates=sum(v["duplicates"] for v in values),
                    lines=sum(v["lines"] for v in values),
                    utilization=(mean(v["used"] for v in values) / SETTINGS.context.budget
                                 if values else None),
                    mean_input_bound=mean(v["input_bound"] for v in values) if values else None)

    regressions = [r for r in complete if not r["v1"]["complete"]]
    diagnostics = dict(later_rank=sum(r["later_rank"] for r in regressions))
    for name in ("historical", "v1"):
        lines = sum(r[name]["lines"] for r in regressions)
        body = sum(r[name]["body"] for r in regressions)
        diagnostics[name] = dict(lines=lines, mean_body=body / lines if lines else None,
                                 repeated_headers=sum(r[name]["repeated_headers"] for r in regressions))
    diagnostics["without"] = {
        k: dict(restored=sum(r["without"][k] for r in regressions),
                complete=sum(r["without"][k] for r in pairs),
                broken=sum(r["v1"]["complete"] and not r["without"][k] for r in pairs))
        for k in FACTORS}
    recovered = sum(r["simulated"]["complete"] for r in losses)
    degraded = sum(not r["simulated"]["complete"] for r in complete)
    return dict(n=len(rows), paired=len(pairs), unavailable=dict(missing),
                outside=sum(r["outside"] for r in pairs),
                top_complete=sum(r["top"] == r["gold"] for r in pairs),
                historical=arm("historical"), simulated=arm("simulated"), v1=arm("v1"),
                v1_recovered=sum(r["v1"]["complete"] for r in losses),
                v1_degraded=len(regressions), v1_diagnostics=diagnostics,
                changed=sum(r["changed"] for r in pairs),
                swaps=sum(any(s["reason"] == "LOCAL_SWAP" for s in r["skipped"]) for r in pairs),
                missed=len(losses), recovered=recovered, degraded=degraded,
                recovery_rate=recovered / len(losses) if losses else None,
                degradation_rate=degraded / len(complete) if complete else None)


def main():
    from deeprag.data.build import frozen_path
    from deeprag.experiments.ledger import publish
    from deeprag.experiments.online_smoke import FROZEN
    from deeprag.multihop import Bundle

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checksums", nargs=4, metavar="SHA256")
    args = parser.parse_args()
    refs = _development_refs(frozen_path(B03_ROOT, SETTINGS.experiment.seed), FROZEN)
    if len(refs) != 100:
        raise DataError("INCOMPLETE_COHORT")
    files, batches, all_rows = {}, {}, []
    for batch, checksum in zip(BATCHES, args.checksums, strict=True):
        path = outside_repo(WORK / (batch + ".json"))
        rows = batch_rows(Bundle.load(path, checksum).data, batch, refs)
        files[batch + ".json"] = rows
        batches[batch] = dict(summarize(rows), checksum=checksum)
        all_rows.extend(rows)
    summary = dict(policy=context.LOCAL, budget=SETTINGS.context.budget,
                   token_limit=SETTINGS.llm.max_input_tokens, batches=batches, total=summarize(all_rows))
    publish(WORK / context.LOCAL, {**files, "summary.json": summary})
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except DataError as exc:
        raise SystemExit(exc.code) from None
    except Exception as exc:
        raise SystemExit("CONTEXT_REPLAY_FAILED " + type(exc).__name__) from None
