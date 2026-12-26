"""Independent, read-only scoring of sealed predictions. Never invoke retrieval or Mock."""

import hashlib
import math
import time
from pathlib import Path

from deeprag.config import SETTINGS
from deeprag.data.build import frozen_path
from deeprag.data.contracts import DataError, digest, write_json
from deeprag.evaluation.hotpot import FIELDS, TOLERANCE, diagnose, execute, export
from deeprag.evaluation.retrieval import reference, score_queries

from .ledger import Ledger, publish, read_json
from .retrieval import _encode
from .smoke import VIEW, catalogs, check_output


def _labels(inputs: dict, refs: list, documents: list) -> dict:
    # Derive reference denominators from the original projection, never the hit list.
    projections = {d["document_id"]: d for d in documents}
    labels = {}
    for ref in refs:
        key = ref["sample_id"]
        q = inputs["queries"][key]
        v = q["scope"]
        originals = {}
        needed = {title for title, _ in ref["gold"]["supporting_facts"]}
        for position, projection in enumerate(ref["document_ids"]):
            doc = projections[projection]
            title = doc["document_title"]
            if title in needed:
                originals[title] = {"position": position,
                                    "sentences": [x["text"] for x in doc["sentences"]]}
        labels[key] = {"sample_id": key, "question": q["question"], "origin": ref["origin"],
                       "corpus_version": v, "facts": ref["gold"]["supporting_facts"],
                       "originals": originals}
    return labels


def _retrieval(inputs: dict, rows: list, refs: list, chunks: dict, labels: dict) -> dict:
    scopes = {}
    for v, spec in inputs["scopes"].items():
        scopes[v] = {"catalog": chunks[v], "aliases": spec["aliases"],
                     "index_version": spec["index_version"],
                     "participants": spec["spec"]["participants"]}
    metrics, detail = score_queries([r["sample_id"] for r in refs], labels, scopes, rows)
    return {"metrics.json": {"mode": "retrieval_only", **metrics}, "per_query.jsonl": detail}


def _retention(rows: list, inputs: dict, chunks: dict, labels: dict) -> dict:
    """Separate retrieval misses from losses to a finite context budget."""
    details = []
    for row in rows:
        key = row["sample_id"]
        v = inputs["queries"][key]["scope"]
        gold = reference(labels[key], inputs["scopes"][v]["aliases"]).sentences
        hits = {(chunks[v][cid].document_id, i) for cid in row["packing"]["retrieved"]
                for i in chunks[v][cid].sentence_ids}
        visible = {(ref["document_id"], ref["sent_id"]) for ref in row["mapping"].values()}
        if not visible <= hits:
            raise DataError("PACKING_OUT_OF_SCOPE")
        found, kept = len(gold & hits), len(gold & visible)
        details.append({"sample_id": key, "gold": len(gold), "retrieved": found, "kept": kept,
                        "retention": kept / found if found else None,
                        "sentence_recall": kept / len(gold), "complete": kept == len(gold)})
    ratios = [r["retention"] for r in details if r["retention"] is not None]
    return {"rows": details, "n": len(rows), "retention_n": len(ratios),
            "retention": math.fsum(ratios) / len(ratios) if ratios else None,
            "sentence_recall": math.fsum(r["sentence_recall"] for r in details) / len(rows),
            "complete": sum(r["complete"] for r in details) / len(rows)}


def _mock(root: Path, folder: Path, inputs: dict, refs: list, rows: list, chunks: dict,
          labels: dict) -> dict:
    maps = {r["sample_id"]: r["mapping"] for r in rows}
    by_id = {key: chunks[q["scope"]] for key, q in inputs["queries"].items()}
    official, gold, diagnostics = export(refs, [r["prediction"] for r in rows], maps, by_id)
    report = execute(root / "upstream/hotpot", official, gold)
    independent = diagnose(official, gold)
    if report["error"] or not all(math.isclose(
            report["metrics"][f], independent["macro"][f], abs_tol=TOLERANCE, rel_tol=0)
            for f in FIELDS):
        write_json(folder / f"scorer-failure-{time.time_ns()}.json", report)
        raise DataError(report["error"] or "DIAGNOSTIC_MISMATCH")
    independent["packing"] = _retention(rows, inputs, chunks, labels)
    metrics = {"mode": "mock", "quality_claim": False, "n": len(rows),
               "official": report["metrics"], "errors": sum(bool(r["error"]) for r in rows),
               "warnings": len(report["warnings"])}
    return {"official.json": official, "scorer.json": report, "metrics.json": metrics,
            "diagnostic.json": independent, "citations.jsonl": diagnostics}


def check_scores(ledger: Ledger, files: dict | None = None) -> None:
    folder = ledger.path.parent / "evaluation"
    seal = ledger.seals.get("evaluation")
    if seal is None and not folder.exists() and files is None:
        return
    if folder.is_symlink() or not folder.is_dir():
        raise DataError("MISSING_EVALUATION")
    hashes = {}
    for path in folder.iterdir():
        if not path.is_file() or path.is_symlink():
            raise DataError("BAD_EVALUATION")
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if seal is not None and digest(hashes) != seal:
        raise DataError("CORRUPT_EVALUATION")
    if files is not None:
        expected = {k: hashlib.sha256(_encode(k, v)).hexdigest() for k, v in files.items()}
        if expected != hashes:
            raise DataError("REPLAY_MISMATCH")
        if seal is None:
            ledger.seal("evaluation", digest(hashes))


def score(root: Path, ledger: Ledger, bundle: dict, mode: str, replay: bool) -> dict:
    check_output(ledger, required=True)
    folder = ledger.path.parent
    check_scores(ledger)
    if replay and "evaluation" not in ledger.seals:
        raise DataError("NO_SEALED_EVALUATION")
    refs = read_json(frozen_path(root, SETTINGS.experiment.seed) / VIEW)
    if [r["sample_id"] for r in refs] != ledger.keys:
        raise DataError("SCORE_MEMBERSHIP")
    chunks = catalogs(bundle)
    rows = ledger.outputs()["predictions.jsonl"]
    documents = read_json(frozen_path(root, SETTINGS.experiment.seed) / "visible/Smoke/documents.json")
    labels = _labels(bundle, refs, documents)
    if mode == "retrieval_only":
        files = _retrieval(bundle, rows, refs, chunks, labels)
    elif mode == "mock":
        files = _mock(root, folder, bundle, refs, rows, chunks, labels)
    else:
        raise DataError("INVALID_MODE")
    destination = folder / "evaluation"
    if not destination.exists() and not replay:
        publish(destination, files)
    check_scores(ledger, files)
    return {"mode": "replay" if replay else mode, "origin": mode,
            "metrics_digest": digest(files["metrics.json"]), "files": len(files)}
