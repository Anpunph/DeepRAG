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
    new = context.govern(item, hits, [t["query"] for t in traces], ranking["origins"],
                         subjects=plan.get("subjects", ()) if not plan.get("error") else (),
                         binding=result.get("binding"))
    return hits, old, new


def measure(hits, old, new, traces, reference):
    gold = set(map(tuple, reference["gold"]["supporting_facts"]))
    if not gold:
        raise DataError("NO_REFERENCE")
    texts = {(c.document_title, i): normalize(text) for c in hits
             for i, text in zip(c.sentence_ids, c.sentences, strict=True)}
    found = gold & texts.keys()
    pools = []
    for trace in traces:
        ids = {cid for cid, _ in trace["reranked"][:10]}
        pools.append(found & {(c.document_title, i) for c in hits if c.chunk_id in ids
                              for i in c.sentence_ids})
    # Only count distinct contributions, never credit a shared hit twice.
    unique = [pools[0] - pools[1], pools[1] - pools[0]] if len(pools) == 2 else []

    def metrics(packed):
        visible = [(r["title"], r["sent_id"]) for r in packed.mapping.values()]
        kept = gold.intersection(visible)
        reasons = {(s["title"], s["sent_id"]): s["reason"] for s in packed.stats["skipped"]}
        if not kept <= found or not found - kept <= reasons.keys():
            raise DataError("EVIDENCE_CONSERVATION")
        used = packed.stats["used"]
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
                    duplicates=len(visible) - len({texts[k] for k in visible}),
                    lines=len(visible), used=used, input_bound=bound)

    return dict(gold=len(gold), top=len(found), outside=len(gold - found),
                per_hop=[len(p) for p in pools],
                historical=metrics(old), simulated=metrics(new),
                mapping=new.mapping, skipped=new.stats["skipped"], allocation=new.stats["allocation"])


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

    recovered = sum(r["simulated"]["complete"] for r in losses)
    degraded = sum(not r["simulated"]["complete"] for r in complete)
    return dict(n=len(rows), paired=len(pairs), unavailable=dict(missing),
                outside=sum(r["outside"] for r in pairs),
                top_complete=sum(r["top"] == r["gold"] for r in pairs),
                historical=arm("historical"), simulated=arm("simulated"),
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
    summary = dict(policy=context.POLICY, budget=SETTINGS.context.budget,
                   token_limit=SETTINGS.llm.max_input_tokens, batches=batches, total=summarize(all_rows))
    publish(WORK / context.POLICY, {**files, "summary.json": summary})
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except DataError as exc:
        raise SystemExit(exc.code) from None
    except Exception as exc:
        raise SystemExit("CONTEXT_REPLAY_FAILED " + type(exc).__name__) from None
