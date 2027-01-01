"""Offline Development replay of sealed E6-v2 rankings. No retrieval or QA."""
import argparse
import json
from collections import Counter
from dataclasses import asdict
from statistics import mean

from deeprag.config import B03_ROOT, SETTINGS
from deeprag.data.contracts import DataError, digest, outside_repo
from deeprag.evaluation.evidence import mapped_keys, sentence_map, support_keys
from deeprag.generation import context, offline
from deeprag.query.constraints import normalize
from deeprag.retrieval.chunks import Chunk

from .e6_pair import BATCHES, WORK, _development_refs

FACTORS = ("share", "attributes", "similarity")
OUTPUT = "coverage-v2-diagnostics"


def replay(result, *, compare=False):
    """Reproduce the historical render before comparing the same ranked candidates."""
    item = offline.QuestionInput(**result["trial"]["item"])
    traces = result["traces"]
    ranking = result["ranking"]
    chunks = {cid: row for t in traces for cid, row in t["chunks"].items()}
    hits = [Chunk.parse(chunks[k]) for k in ranking["order"][:SETTINGS.retrieval.top_k]]
    leaders = tuple(t["reranked"][0][0] for t in traces if t["reranked"])
    audit = dict(token_skips=set())
    old = offline.pack(item, hits, fits=context.fits, token_skips=audit["token_skips"],
                       leaders=leaders if len(set(leaders)) > 1 else ())
    if digest(asdict(old)) != digest(result["packed"]):
        raise DataError("HISTORICAL_PACK_DRIFT")
    plan = result.get("plan") or {}
    hints = dict(subjects=plan.get("subjects", ()) if not plan.get("error") else (),
                 binding=result.get("binding"))
    queries = [t["query"] for t in traces]
    variants = {factor: context.govern(item, hits, queries, ranking["origins"],
                                       without=factor, **hints) for factor in (None, *FACTORS)}
    new = context.refine(item, hits, old, diagnostics=audit, **hints)
    alternative = None
    if compare:
        diagnostics = {}
        expanded = context.refine(item, hits, old, eligibility_queries=queries,
                                  diagnostics=diagnostics, **hints)
        alternative = expanded, diagnostics
    return hits, old, new, variants, audit, alternative


def _repairs(hits, old, audit, gold, before, lost, ranks):
    """Join labels only after selection. Probe each miss against the unchanged old pack."""
    protected, trials = audit["protected"], audit["trials"]
    result = dict(protection=[dict(fact=k, reasons=v) for k, v in protected.items()],
                  trials=[dict(fact=k, **v) for k, v in trials.items()])
    if not lost:
        return result
    cost = context.grouped_cost(hits, old.request, audit["bound"])

    def fits(keys):
        chars, bound = cost(keys)
        return chars <= old.stats["budget"] and bound <= SETTINGS.llm.max_input_tokens

    if gold <= ranks.keys():
        result["gold_fits"] = fits(gold) and all(x["reason"] != "EMPTY" for x in lost)
    for entry in lost:
        k = entry["fact"]
        entry["rank"] = ranks[k]
        if entry["reason"] == "EMPTY":
            entry["opportunity"] = "empty"
            continue
        trial = trials[k]
        entry.update(kind=trial["kind"], outcome=trial["outcome"])
        wanted = before | {k}
        if fits(wanted):
            entry["opportunity"] = "append"
            continue
        # Only count exchanges that preserve every already visible supporting sentence.
        options = [tail for tail in sorted(before - gold) if fits(wanted - {tail})]
        entry["fitting_tails"] = options
        if any(not protected[tail] for tail in options):
            entry["opportunity"] = "eligible" if trial["initial_eligible"] else "ineligible"
        elif options:
            entry["opportunity"] = "protected_only"
        else:
            entry["opportunity"] = "budget" if before - gold else "no_non_gold"
    return result


def measure(hits, old, new, variants, audit, alternative, traces, reference):
    texts = sentence_map(hits)
    gold = support_keys(reference, texts)
    catalog = {c.chunk_id: c for c in hits}
    titles = {c.document_id: c.document_title for c in hits}
    ranks = {}
    for rank, c in enumerate(hits, 1):
        for i in c.sentence_ids:
            ranks.setdefault((c.document_id, i), rank)
    found = gold & texts.keys()
    pools = []
    for trace in traces:
        ids = {cid for cid, _ in trace["reranked"][:10]}
        pools.append(found & {(c.document_id, i) for c in hits if c.chunk_id in ids
                              for i in c.sentence_ids})
    # Only count distinct contributions, never credit a shared hit twice.
    unique = [pools[0] - pools[1], pools[1] - pools[0]] if len(pools) == 2 else []

    def metrics(packed, visible, bound, token_skips=()):
        kept = gold.intersection(visible)
        reasons = {(s["document_id"], s["sent_id"]): s["reason"] for s in packed.stats["skipped"]}
        reasons.update(dict.fromkeys(token_skips, "TOKEN_BOUND"))
        if not kept <= found or not found - kept <= reasons.keys():
            raise DataError("EVIDENCE_CONSERVATION")
        used = packed.stats["used"]
        body = sum(len(texts[k]) for k in visible)
        markers = sum(len(token) + 4 for token in packed.mapping)
        headings = used - body - markers
        repeated = headings - sum(len(titles[d]) + 3 for d in {d for d, _ in visible})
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

    def local_metrics(packed, visible, diagnostics):
        blocked = {k for k, t in diagnostics["trials"].items()
                   if t["direct"] == "TOKEN_BOUND" and k not in visible}
        bound = diagnostics.get("new_bound", diagnostics["bound"])
        return metrics(packed, visible, bound, blocked)

    v1 = variants[None]
    before = mapped_keys(old.mapping, catalog)
    after = mapped_keys(new.mapping, catalog)
    selected = mapped_keys(v1.mapping, catalog)
    added = selected - before
    lost = gold & (before - selected)
    historical = metrics(old, before, audit["bound"], audit["token_skips"])
    repairs = _repairs(hits, old, audit, gold, before, historical["lost"], ranks)
    official = set(map(tuple, reference["gold"]["supporting_facts"]))
    collisions = {k for k in texts if (titles[k[0]], k[1]) in official and k not in gold}
    row = dict(gold=len(gold), top=len(found), outside=len(gold - found),
               per_hop=[len(p) for p in pools],
               historical=historical, v1=metrics(v1, selected, v1.stats["input_bound"]),
               simulated=local_metrics(new, after, audit),
               repairs=repairs, version_collisions=sorted(collisions),
               later_rank=any(ranks[a] > ranks[b] for a in added for b in lost),
               without={k: gold <= mapped_keys(variants[k].mapping, catalog) for k in FACTORS},
               changed=before != after,
               mapping=new.mapping, skipped=new.stats["skipped"])
    if alternative:
        packed, diagnostics = alternative
        visible = mapped_keys(packed.mapping, catalog)
        row["eligibility"] = dict(
            local_metrics(packed, visible, diagnostics), mapping=packed.mapping, skipped=packed.stats["skipped"],
            trials=[dict(fact=k, **v) for k, v in diagnostics["trials"].items()],
            changed=visible != after, gained=sorted(gold & (visible - after)),
            dropped=sorted(gold & (after - visible)))
    return row


def batch_rows(data, batch, refs, *, compare=False):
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
            row.update(measure(*replay(result, compare=compare), result["traces"], ref))
        rows.append(row)
    return rows


def _trial_counts(groups):
    trials = [trial for group in groups for trial in group]
    attempts = [reason for trial in trials for _, reason in trial["attempts"]]
    return dict(
        candidates=dict(Counter(t["kind"] for t in trials)),
        outcomes=dict(Counter(t["outcome"] for t in trials)),
        direct_limits=dict(Counter(t["direct"] for t in trials if t["direct"])),
        attempted_rows=sum(any(t["attempts"] for t in group) for group in groups),
        attempts=len(attempts), swap_limits=dict(Counter(reason for reason in attempts if reason)))


def _repair_summary(pairs, losses):
    protection = [p["reasons"] for r in pairs for p in r["repairs"]["protection"]]
    missed = [x for r in losses for x in r["historical"]["lost"]]
    single = [r["historical"]["lost"][0] for r in losses if len(r["historical"]["lost"]) == 1]
    return dict(
        **_trial_counts([r["repairs"]["trials"] for r in pairs]),
        protected=sum(bool(p) for p in protection), removable=protection.count([]),
        protections=dict(Counter(reason for p in protection for reason in p)),
        missed_rows=len(losses), missed_lines=len(missed),
        historical_limits=dict(Counter(x["reason"] for x in missed)),
        missed_kinds=dict(Counter(x.get("kind", "empty") for x in missed)),
        missed_outcomes=dict(Counter(x.get("outcome", "empty") for x in missed)),
        gold_fits=sum(r["repairs"]["gold_fits"] for r in losses),
        opportunities=dict(Counter(x["opportunity"] for x in missed)),
        single_gap_rows=dict(Counter(x["opportunity"] for x in single)))


def _comparison(pairs, losses):
    arms = [r["eligibility"] for r in pairs]
    groups = [a["trials"] for a in arms]
    eligible = [t for group in groups for t in group if t["new_clues"] and t["direct"]]
    missed, single = Counter(), []
    missed_eligible = 0
    for row in losses:
        lost = row["historical"]["lost"]
        trials = {tuple(t["fact"]): t for t in row["eligibility"]["trials"]}
        for entry in lost:
            if entry["reason"] == "EMPTY":
                missed["empty"] += 1
                continue
            trial = trials[tuple(entry["fact"])]
            missed[trial["outcome"]] += 1
            missed_eligible += bool(trial["new_clues"] and trial["direct"])
        if len(lost) == 1 and lost[0]["opportunity"] == "ineligible":
            single.append(row)
    return dict(
        **_trial_counts(groups),
        eligible_ordinary=len(eligible), risk_skips=sum(t["risk_skips"] for t in eligible),
        eligible_outcomes=dict(Counter(t["outcome"] for t in eligible)),
        missed_eligible=missed_eligible, missed_outcomes=dict(missed),
        swaps=sum(t["outcome"] == "swapped" for group in groups for t in group),
        changed=sum(a["changed"] for a in arms),
        gained=sum(len(a["gained"]) for a in arms), dropped=sum(len(a["dropped"]) for a in arms),
        recovered=sum(not r["simulated"]["complete"] and r["eligibility"]["complete"] for r in pairs),
        degraded=sum(r["simulated"]["complete"] and not r["eligibility"]["complete"] for r in pairs),
        single_gap_n=len(single), single_gap_complete=sum(r["eligibility"]["complete"] for r in single))


def summarize(rows, *, compare=False):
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
    comparison = dict(eligibility=arm("eligibility"), vs_v2=_comparison(pairs, losses)) if compare else {}
    return dict(n=len(rows), paired=len(pairs), unavailable=dict(missing), **comparison,
                outside=sum(r["outside"] for r in pairs),
                version_collision_rows=sum(bool(r["version_collisions"]) for r in pairs),
                repairs=_repair_summary(pairs, losses),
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
    parser.add_argument("--eligibility", action="store_true", help="Pair expanded eligibility with original v2")
    parser.add_argument("checksums", nargs=4, metavar="SHA256")
    args = parser.parse_args()
    refs = _development_refs(frozen_path(B03_ROOT, SETTINGS.experiment.seed), FROZEN)
    if len(refs) != 100:
        raise DataError("INCOMPLETE_COHORT")
    files, batches, all_rows = {}, {}, []
    for batch, checksum in zip(BATCHES, args.checksums, strict=True):
        path = outside_repo(WORK / (batch + ".json"))
        rows = batch_rows(Bundle.load(path, checksum).data, batch, refs, compare=args.eligibility)
        files[batch + ".json"] = rows
        batches[batch] = dict(summarize(rows, compare=args.eligibility), checksum=checksum)
        all_rows.extend(rows)
    summary = dict(policy=context.LOCAL, budget=SETTINGS.context.budget,
                   token_limit=SETTINGS.llm.max_input_tokens, batches=batches,
                   total=summarize(all_rows, compare=args.eligibility))
    if args.eligibility:
        summary["comparison"] = context.ELIGIBILITY
    publish(WORK / (context.ELIGIBILITY if args.eligibility else OUTPUT), {**files, "summary.json": summary})
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except DataError as exc:
        raise SystemExit(exc.code) from None
    except Exception as exc:
        raise SystemExit("CONTEXT_REPLAY_FAILED " + type(exc).__name__) from None
