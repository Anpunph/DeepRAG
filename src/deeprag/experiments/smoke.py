"""Pinned Smoke-only inputs. Private A03 labels are not sent to either worker."""

import hashlib
import re
import tempfile
from importlib.metadata import version
from pathlib import Path

from deeprag.config import SETTINGS
from deeprag.data.build import frozen_path
from deeprag.data.contracts import DataError, digest, outside_repo
from deeprag.data.corpus import APPROVED_MANIFEST, PROTOCOLS, RULES, build_scope, verified_inputs
from deeprag.data.freeze import _rename_once
from deeprag.data.quarantine import parse_policy
from deeprag.data.snapshot import location, verified_bytes
from deeprag.evaluation.hotpot import UPSTREAM
from deeprag.generation.offline import MOCK_VERSION, PACKING
from deeprag.retrieval.bm25 import CONFIG
from deeprag.retrieval.chunks import Chunk

from .benchmark import code_stamp
from .ledger import LIMIT, Ledger, publish, read_json
from .retrieval import POLICY, _encode, _store

MODES = ("retrieval_only", "mock")
VIEW = "private/Smoke/evaluation.json"


def path_for(root: Path, run_id: str) -> Path:
    if not re.fullmatch("[a-zA-Z0-9_-]{1,80}", run_id):
        raise DataError("INVALID_RUN_ID")
    path = outside_repo(root) / "runs" / run_id
    if outside_repo(path) != path:
        raise DataError("UNSAFE_RUN_PATH")
    return path


def configuration(mode: str, protocol: str) -> dict:
    if mode not in MODES or protocol not in PROTOCOLS:
        raise DataError("INVALID_EXPERIMENT")
    return {"mode": mode, "partition": "Smoke", "protocol": protocol, "seed": SETTINGS.experiment.seed,
            "index": CONFIG, "rules": RULES, "depth": "all-term-matches",
            "k": list(SETTINGS.evaluation.top_k_values),
            "packing": PACKING, "mock": MOCK_VERSION if mode == "mock" else None,
            "model_calls": 0, "cost": 0, "cache": "run-local-index", "max_attempts": LIMIT,
            "scorer": UPSTREAM, "ujson": version("ujson"), "version": "phase1a-smoke-v1"}


def _prepare_inputs(root: Path, protocol: str) -> tuple[dict, list, dict]:
    data, batches = verified_inputs(root, POLICY)
    items, _ = batches["Smoke"]
    groups = [[x] for x in items] if protocol == "Distractor" else [items]
    bundle = {"queries": {}, "scopes": {}}
    for group in groups:
        corpus = build_scope("Smoke", protocol, group)
        chunks = corpus.public()["chunks"]
        idx = digest({"corpus": corpus.version, "config": CONFIG, "chunks": chunks})
        bundle["scopes"][corpus.version] = {"spec": corpus.spec, "chunks": chunks,
                                            "index_version": idx, "aliases": corpus.aliases}
        for item in group:
            bundle["queries"][item.sample_id] = {"question": item.question, "scope": corpus.version}
    return data, [x.sample_id for x in items], bundle


def _check_inputs(root: Path, data: dict, keys: list, bundle: dict, protocol: str) -> str:
    if (digest(data) != APPROVED_MANIFEST or len(keys) != 20 or len(set(keys)) != 20
            or set(bundle["queries"]) != set(keys)):
        raise DataError("FROZEN_INPUT_MISMATCH")
    verified_bytes(location(root))
    policy = parse_policy(POLICY.read_bytes())
    if policy["sample_id"] in keys or data["quarantine_policy_digest"] != digest(policy):
        raise DataError("POLICY_MISMATCH")
    target = frozen_path(root, SETTINGS.experiment.seed)
    if outside_repo(target) != target:
        raise DataError("INVALID_FROZEN_PATH")
    manifest = read_json(target / "manifest.json")
    if (digest(manifest["manifest"]) != APPROVED_MANIFEST
            or manifest["manifest_digest"] != APPROVED_MANIFEST
            or digest(manifest["assignment"]) != data["split_identity_digest"]):
        raise DataError("FROZEN_MANIFEST_MISMATCH")
    parts = manifest["assignment"]["partitions"]
    smoke, = (p for p in parts if p["name"] == "Smoke")
    if [key for g in smoke["groups"] for key in g["sample_ids"]] != keys:
        raise DataError("INVALID_SMOKE_MEMBERSHIP")
    required = {f"private/{name}/evaluation.json"
                for name in ("Smoke", "Development", "Final", "Reserve")}
    required.update(f"visible/{name}/{kind}.json" for name in ("Smoke", "Development")
                    for kind in ("documents", "questions"))
    if set(manifest["files"]) != required:
        raise DataError("FROZEN_FILE_SET")
    for name, checksum in manifest["files"].items():
        path = target / name
        if (not path.resolve().is_relative_to(target) or path.resolve() != path.absolute()
                or hashlib.sha256(path.read_bytes()).hexdigest() != checksum):
            raise DataError("FROZEN_FILE_MISMATCH")
    scopes = bundle["scopes"]
    if len(scopes) != (20 if protocol == "Distractor" else 1):
        raise DataError("SCOPE_COUNT")
    for v, s in scopes.items():
        spec = s["spec"]
        participants = sorted(k for k in keys if bundle["queries"][k]["scope"] == v)
        if (not participants or spec["participants"] != participants
                or spec["partition"] != "Smoke" or spec["protocol"] != protocol
                or digest(spec) != v or spec["rules"] != RULES
                or [c["chunk_id"] for c in s["chunks"]] != spec["chunks"]
                or digest({"corpus": v, "config": CONFIG, "chunks": s["chunks"]})
                != s["index_version"]):
            raise DataError("INDEX_OR_SCOPE_MISMATCH")
    return digest(manifest)


def create(root: Path, run_id: str, mode: str, protocol: str, source: str | None) -> Path:
    target = path_for(root, run_id)
    if target.exists():
        raise DataError("RUN_EXISTS")
    config = configuration(mode, protocol)
    if bool(source) != (mode == "mock") or source == run_id:
        raise DataError("INVALID_SOURCE")
    parent = None
    if source:
        source_path = path_for(root, source)
        ref, bundle = inputs(root, source_path, "retrieval_only", protocol)
        upstream = Ledger(source_path, ref)
        check_output(upstream, required=True)
        parent = {"run_id": source, "manifest": digest(ref), "results": upstream.seals["output"]}
        data, keys = ref["data"], ref["participants"]
    else:
        data, keys, bundle = _prepare_inputs(root, protocol)
    frozen = _check_inputs(root, data, keys, bundle, protocol)
    stamp = code_stamp()
    manifest = {**SETTINGS.offline(mode, protocol).snapshot(),
                "run_id": run_id, "config": config, "config_digest": digest(config),
                "code": stamp, "data": data, "data_digest": APPROVED_MANIFEST,
                "frozen_digest": frozen, "participants": keys, "source": parent,
                "bundle_digest": digest(bundle),
                "indices": {v: s["index_version"] for v, s in bundle["scopes"].items()}}
    # Stage the initial empty journal with the run, before making its name visible.
    target.parent.mkdir(mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".init-") as tmp:
        pending = Path(tmp)
        _store(pending, {"manifest.json": manifest, "inputs.json": bundle})
        Ledger(pending, manifest, create=True)
        _rename_once(pending, target)
    return target


def inputs(root: Path, folder: Path, mode: str, protocol: str) -> tuple[dict, dict]:
    manifest = read_json(folder / "manifest.json")
    config = configuration(mode, protocol)
    current = code_stamp()
    snapshot = SETTINGS.offline(mode, protocol).snapshot()
    if (any(manifest.get(k) != v for k, v in snapshot.items())
            or manifest["run_id"] != folder.name or manifest["config"] != config
            or digest(config) != manifest["config_digest"]
            or manifest["data_digest"] != APPROVED_MANIFEST
            or manifest["code"]["code_digest"] != current["code_digest"]
            or manifest["code"]["python"] != current["python"]
            or bool(manifest["source"]) != (mode == "mock")):
        raise DataError("RUN_MISMATCH")
    bundle = read_json(folder / "inputs.json")
    if (digest(bundle) != manifest["bundle_digest"]
            or manifest["indices"] != {v: s["index_version"] for v, s in bundle["scopes"].items()}
            or _check_inputs(root, manifest["data"], manifest["participants"], bundle, protocol)
            != manifest["frozen_digest"]):
        raise DataError("INPUT_MISMATCH")
    return manifest, bundle


def check_output(ledger: Ledger, *, required: bool = False) -> None:
    target = ledger.path.parent / "output"
    if "output" not in ledger.seals and not target.exists() and not required:
        return
    if not ledger.complete or target.is_symlink() or not target.is_dir():
        raise DataError("MISSING_OUTPUT")
    expected = ledger.outputs()
    if set(p.name for p in target.iterdir()) != set(expected):
        raise DataError("OUTPUT_FILES")
    for name, value in expected.items():
        path = target / name
        if path.is_symlink() or not path.is_file() or path.read_bytes() != _encode(name, value):
            raise DataError("OUTPUT_MISMATCH")
    if (required or "output" in ledger.seals) and ledger.seals.get("output") != digest(expected):
        raise DataError("NOT_SEALED")


def seal_output(ledger: Ledger) -> None:
    if not ledger.complete or "output" in ledger.seals:
        return
    target = ledger.path.parent / "output"
    if not target.exists():
        publish(target, ledger.outputs())
    check_output(ledger)
    ledger.seal("output", digest(ledger.outputs()))


def catalogs(bundle: dict) -> dict:
    return {v: {c["chunk_id"]: Chunk.parse(c) for c in s["chunks"]}
            for v, s in bundle["scopes"].items()}
