"""Offline retrieval CLI. Run, score and replay are separate processes."""

import argparse
import hashlib
import json
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from deeprag.data.contracts import REVISION, DataError, canonical, digest, outside_repo
from deeprag.data.corpus import APPROVED_MANIFEST, PROTOCOLS, RULES, SIZES, verified_inputs
from deeprag.data.freeze import _rename_once
from deeprag.evaluation.retrieval import KS, score_queries
from deeprag.retrieval.bm25 import CONFIG
from deeprag.retrieval.chunks import Chunk

from .benchmark import PROJECT, code_stamp, performance, run_protocol

FILES = ("catalogs.json", "private/aliases.json", "private/labels.json",
         "predictions.jsonl", "events.jsonl")
POLICY = PROJECT / "policies/quarantine-v1.json"


def _encode(name: str, value: object) -> bytes:
    if name.endswith(".jsonl"):
        return b"".join(canonical(row) + b"\n" for row in value)
    return canonical(value)


def _store(directory: Path, values: dict) -> dict:
    hashes = {}
    for name, value in values.items():
        data = _encode(name, value)
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            output.write(data)
        if path.read_bytes() != data:
            raise DataError("INCOMPLETE_WRITE")
        hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


def retrieve(root: Path, target: Path) -> None:
    if target.exists():
        raise DataError("RUN_EXISTS")
    data_manifest, batches = verified_inputs(root, POLICY)
    stamp = code_stamp()
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".pending-") as tmp:
        directory = Path(tmp)
        checks = {}
        for name, (items, facts) in batches.items():
            for protocol in PROTOCOLS:
                run = run_protocol(name, protocol, items, facts)
                folder = directory / name / protocol
                fields = ("catalogs", "aliases", "labels", "predictions", "events")
                hashes = _store(folder, {k: run[v] for k, v in zip(FILES, fields, strict=True)})
                manifest = {"version": "retrieval-only-v1", "run_id": target.name,
                            "created_utc": datetime.now(UTC).isoformat(), "code": stamp,
                            "data": data_manifest, "data_digest": APPROVED_MANIFEST,
                            "license": "CC-BY-SA-4.0", "protocol": protocol, "partition": name,
                            "participants": [x.sample_id for x in items], "candidates_used": True,
                            "rules": RULES, "k": KS, "index": CONFIG, "scopes": run["specs"],
                            "corpus": run["stats"], "files": hashes}
                checks[f"{name}/{protocol}"] = _store(folder, {"manifest.json": manifest})[
                    "manifest.json"]
                print(name, protocol, "retrieved", len(items), flush=True)
        if code_stamp()["code_digest"] != stamp["code_digest"]:
            raise DataError("CODE_CHANGED")
        _store(directory, {"checksums.json": checks})
        _rename_once(directory, target)


def _read(folder: Path, name: str, checksum: str) -> object:
    path = folder / name
    if path.resolve() != path.absolute():
        raise DataError("UNSAFE_ARTIFACT_PATH")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != checksum:
        raise DataError("CORRUPT_ARTIFACT")
    if name.endswith(".jsonl"):
        return [json.loads(row) for row in data.splitlines()]
    return json.loads(data)


def load_run(target: Path, name: str, protocol: str) -> tuple[dict, dict, dict, list, list]:
    if name not in SIZES or protocol not in PROTOCOLS:
        raise DataError("ACCESS_DENIED")
    folder = target / name / protocol
    checks = json.loads((target / "checksums.json").read_bytes())
    manifest = _read(folder, "manifest.json", checks[f"{name}/{protocol}"])
    if (digest(manifest["data"]) != APPROVED_MANIFEST
            or manifest["data"]["revision"] != REVISION or manifest["protocol"] != protocol
            or manifest["partition"] != name or len(manifest["participants"]) != SIZES[name]
            or manifest["index"] != CONFIG or manifest["k"] != list(KS)
            or manifest["rules"] != RULES):
        raise DataError("WRONG_RUN")
    catalogs, aliases, labels, predictions, events = [
        _read(folder, file, manifest["files"][file]) for file in FILES]
    scopes = {}
    members = []
    for version, meta in manifest["scopes"].items():
        spec = meta["spec"]
        keys = spec["participants"]
        if (digest(spec) != version or spec["protocol"] != protocol or spec["partition"] != name
                or digest(aliases[version]) != meta["mapping_digest"]
                or digest(catalogs[version]) != meta["visible_digest"]
                or (protocol == "Distractor" and len(keys) != 1)
                or (protocol == "Pooled" and len(manifest["scopes"]) != 1)):
            raise DataError("SCOPE_MISMATCH")
        chunks = [Chunk.parse(c) for c in catalogs[version]]
        if ([c.chunk_id for c in chunks] != spec["chunks"]
                or digest({"corpus": version, "config": CONFIG,
                           "chunks": catalogs[version]}) != meta["index_version"]):
            raise DataError("INDEX_MISMATCH")
        members.extend(keys)
        scopes[version] = {"participants": keys, "aliases": aliases[version],
                           "catalog": {c.chunk_id: c for c in chunks},
                           "index_version": meta["index_version"]}
    if sorted(members) != sorted(manifest["participants"]):
        raise DataError("SCOPE_MEMBERSHIP")
    return manifest, labels, scopes, predictions, events


def _score(target: Path, name: str, protocol: str) -> tuple[dict, list, dict]:
    manifest, labels, scopes, predictions, events = load_run(target, name, protocol)
    metrics, rows = score_queries(manifest["participants"], labels, scopes, predictions)
    metrics.update(corpus=manifest["corpus"], timing=performance(events, predictions),
                   input_digest=digest(manifest), formula="retrieval-macro-v1")
    by_id = {p["sample_id"]: p for p in predictions}
    paired = {}
    for row in rows:
        key = row["sample_id"]
        version = labels[key]["corpus_version"]
        docs = {c.document_id for c in scopes[version]["catalog"].values()}
        ranking = by_id.get(key, {}).get("ranking", [])[:10] if not row["error"] else []
        top_docs = {scopes[version]["catalog"][cid].document_id for cid, _ in ranking}
        paired[key] = (row["at"]["10"]["outcome"], docs, top_docs)
    return metrics, rows, paired


def score(target: Path, replay: bool) -> None:
    destination = target / "evaluation"
    if not replay and destination.exists():
        raise DataError("EVALUATION_EXISTS")
    results = {}
    seen = set()
    for name in SIZES:
        pairs = {}
        for protocol in PROTOCOLS:
            metrics, rows, pairs[protocol] = _score(target, name, protocol)
            prefix = f"{name}/{protocol}/"
            failures = [row for row in rows if row["error"] or any(
                not k["complete"] for k in row["at"].values())]
            results[prefix + "metrics.json"] = metrics
            results[prefix + "per_query.jsonl"] = rows
            results[prefix + "failures.jsonl"] = failures
            print(name, protocol, "N", metrics["n"], "errors", metrics["errors"],
                  "metrics", digest(metrics), flush=True)
        d, p = pairs["Distractor"], pairs["Pooled"]
        if list(d) != list(p) or seen.intersection(d):
            raise DataError("UNPAIRED_RUN")
        seen.update(d)
        lost = [key for key in d if d[key][0] == "complete" and p[key][0] == "miss"]
        results[name + "/paired.json"] = {
            "distractor_hit_pooled_miss": len(lost),
            "with_new_documents_in_top10": sum(bool(p[k][2] - d[k][1]) for k in lost),
            "pooled_hit_distractor_miss": sum(p[k][0] == "complete" and d[k][0] == "miss"
                                               for k in d)}
    if replay:
        for path, value in results.items():
            if (destination / path).read_bytes() != _encode(path, value):
                raise DataError("REPLAY_MISMATCH")
        print("replay identical", len(results))
    else:
        with tempfile.TemporaryDirectory(dir=target, prefix=".scoring-") as tmp:
            _store(Path(tmp), results)
            _rename_once(Path(tmp), destination)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "score", "replay"])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if not re.fullmatch("[a-zA-Z0-9_-]{1,80}", args.run_id):
            raise DataError("INVALID_RUN_ID")
        root = outside_repo(args.root)
        target = root / "runs" / args.run_id
        if target != outside_repo(target):
            raise DataError("UNSAFE_ARTIFACT_PATH")
        if args.action == "run":
            target.parent.mkdir(mode=0o700, exist_ok=True)
            retrieve(root, target)
        else:
            score(target, args.action == "replay")
    except DataError as exc:
        print(exc.code)
        return 1
    except (OSError, KeyError, TypeError, ValueError):
        print("INVALID_RUN_OR_IO")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
