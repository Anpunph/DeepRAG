"""Authenticate the three frozen campaigns without granting new online or retrieval permissions."""
import asyncio
import json
import subprocess

import yaml

from deeprag.config import CONFIGS, _Strict, hybrid_plan
from deeprag.data.contracts import DataError, digest, outside_repo
from deeprag.retrieval.dense import sha

from .benchmark import PROJECT, code_stamp
from .dense_inputs import read_sealed
from .hybrid_inputs import TARGET, cases, settings, verify_sources
from .hybrid_run import authorize, parents
from .ledger import read_json
from .hybrid_score import OUTPUT, PLAN, RECEIPT, match, sealed

BASE = "f46fc3b6f6ec291a9f93371ef6f2df18a1d5e691"
CONFIG = "1695c4a6cca9e4825aa22eb15a01fccaed1bc1fccbc056ecb42ed721acf56e3a"
CHECKS = "559e6a9ab30e0472b472c0d43c7ba388c656d967e393ba1ff209ddeccd544c91"
POLICIES = {"p201-score-v1.json": "b24b566a1f55922259bd647d7c5eb442fa427fdc77711e132304c0f01d31b2eb",
            "p204-score-v1.json": "a4b3ddd00e9ea4cd6baf841a4ee5cc1f4fd1a4eff96b506f74989889c34e9f0b"}


def config(folder=CONFIGS) -> dict:
    path = folder / "diagnostics.yaml"
    if path.is_symlink() or path.stat().st_size > 16384:
        raise DataError("DIAGNOSTIC_CONFIG")
    data = yaml.load(path.read_bytes(), Loader=_Strict)
    if digest(data) != CONFIG:
        raise DataError("DIAGNOSTIC_CONFIG")
    return data


def identity() -> dict:
    cfg = config()
    prior = [read_json(PROJECT / "policies" / name) for name in POLICIES]
    if list(map(digest, prior)) != list(POLICIES.values()):
        raise DataError("CHANGED_POLICY")
    stamp = code_stamp()
    # Preserve *every* historical file including lock and metadata. New diagnostics
    # are separately bound to the full current tree, never authorized as old readers.
    subprocess.run(["git", "merge-base", "--is-ancestor", BASE, "HEAD"], check=True, cwd=PROJECT, env={})
    paths = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", BASE, "src/deeprag"],
                                    cwd=PROJECT, env={}, text=True).splitlines()
    required = [f for f in paths if f.endswith(".py")] + ["pyproject.toml", "uv.lock"]
    if digest({f: stamp["files"].get(f) for f in required}) != prior[1]["reader"]:
        raise DataError("CHANGED_BASE_SOURCES")
    plan = read_sealed(TARGET / "parents", "plan.json", PLAN)
    authorize(plan)
    if (digest(settings(hybrid_plan())) != plan["config_digest"]
            or digest(plan["code"]["files"]) != plan["code"]["code_digest"]
            or plan["code"]["code_digest"] != prior[1]["producer"]
            or prior[0]["ranking_manifest_sha256"] != plan["config"]["parents"][1]
            or (prior[1]["plan"], prior[1]["receipt"]) != (PLAN, RECEIPT)):
        raise DataError("WRONG_PRODUCER")
    return dict(base=BASE, config=cfg, config_sha256=CONFIG, sources=plan["config"]["parents"],
                code=stamp["code_digest"], lock=stamp["files"]["uv.lock"], policies=POLICIES,
                plan=PLAN, receipt=RECEIPT, evaluation=CHECKS, new_calls=0)


def load_sources() -> tuple:
    plan = read_sealed(TARGET / "parents", "plan.json", PLAN)
    journal, outputs = sealed(plan)
    items = cases(hybrid_plan())
    parents(items, plan, False)
    asyncio.run(match(items, plan, journal, outputs))
    checks = read_sealed(OUTPUT, "checksums.json", CHECKS)
    archive = {}
    for name, expected in checks.items():
        path = OUTPUT / name
        raw = path.read_bytes()
        if outside_repo(path) != path or sha(raw) != expected:
            raise DataError("CORRUPT_PAIRED_DATA")
        if name.endswith("paired.jsonl"):
            archive[name.removesuffix("/paired.jsonl")] = list(map(json.loads, raw.splitlines()))
    metrics = read_sealed(OUTPUT, "metrics.json", checks["metrics.json"])
    source = read_sealed(OUTPUT, "source.json", checks["source.json"])
    if (source["plan"] != PLAN or source["receipt"] != RECEIPT
            or source["calls"]["attempts"] != len(journal["events"])):
        raise DataError("WRONG_SOURCE")
    return list(zip(items, outputs, strict=True)), archive, metrics, source, verify_sources()
