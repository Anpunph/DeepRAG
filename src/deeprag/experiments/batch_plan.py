"""Build the sole B04 authorization from sealed A09 Smoke rankings, never its predictions."""
import hashlib
import json
from dataclasses import dataclass

from deeprag.config import B03_REQUEST, B03_ROOT, B03_RUN, B04_RUN, B04_SCOPE, B04_SECONDS, b04_config
from deeprag.data.contracts import DataError, digest
from deeprag.data.corpus import APPROVED_MANIFEST
from deeprag.evaluation.hotpot import UPSTREAM, script_bytes
from deeprag.generation.budget import upper_bound
from deeprag.generation.offline import PACKING
from deeprag.generation.qwen import INSTRUCTIONS, batch_bound, build_request, input_bound
from deeprag.retrieval.bm25 import CONFIG

from .benchmark import PROJECT, code_stamp
from .concurrent import Job
from .flow import _packing, _validate_ranking
from .ledger import Ledger, read_json
from .online_smoke import FROZEN, _smoke_file
from .smoke import catalogs, check_output, path_for

BASE = "7ddf9b439e0bed7730b892fe83d9899556c19f1a"
PROTOCOLS = ("Distractor", "Pooled")
# Original A09 retrieval-only manifest and sealed output digests bind independent IDF scopes.
SOURCES = {
    "Distractor": ("6120e4abd18c40f9b15c6ce17aa2e0ee878a6343f5417e3cbd048ecb4c1c121a",
                   "4591a8407b5dad0fef6d2096f027be11de46ad4715ee292a8d454b9bdaef153b"),
    "Pooled": ("fee20fe504401d427a80d5cdd140924c8b44235ba42be48f0519ac85994abb51",
               "91bf3cefe2558cbf9364765f975c65ec58c5271feff1bec222efd527ad2e51ea"),
}


@dataclass
class Plan:
    protocol: str
    bundle: dict
    chunks: dict
    rankings: list
    jobs: list[Job]
    manifest: dict


def _calibration() -> None:
    folder = path_for(B03_ROOT, B03_RUN)
    previous = read_json(folder / "manifest.json")
    account = read_json(folder / "output/account.json")
    if (digest(previous) != "275b9674da6d60f2469a55591b301be9b5d1f36aa91c409737eb8d73e906efa7"
            or digest(account) != "9d5427dc31311dea0122c838168f51bc5f383241aa2e8af4e4485f2588fa9448"
            or previous["request_sha256"] != B03_REQUEST or account["known_input"] != 466
            or account["dispatches"] != 1 or account["state"] != "success"):
        raise DataError("B04_FRAME_UNVERIFIED")


def _plan(protocol: str, questions: dict) -> Plan:
    cfg = b04_config()
    folder = path_for(B03_ROOT, f"a09v2-{protocol}-fresh-retrieval_only")
    m = read_json(folder / "manifest.json")
    bundle = read_json(folder / "inputs.json")
    expected, seal = SOURCES[protocol]
    if (digest(m) != expected or m["frozen_digest"] != FROZEN or m["data_digest"] != APPROVED_MANIFEST
            or m["config"]["index"] != CONFIG or m["participants"] != list(questions)
            or digest(bundle) != m["bundle_digest"] or set(bundle["queries"]) != set(questions)
            or len(bundle["scopes"]) != (1 if protocol == "Pooled" else 20)):
        raise DataError("B04_SOURCE_MISMATCH")
    source = Ledger(folder, m)
    check_output(source, required=True)
    if source.seals["output"] != seal:
        raise DataError("B04_SOURCE_MISMATCH")
    chunks = catalogs(bundle)
    jobs, rankings, items = [], [], []
    for key, question in questions.items():
        row = source.last[key]["result"]
        q = bundle["queries"][key]
        scope = q["scope"]
        spec = bundle["scopes"][scope]["spec"]
        participants = set(questions) if protocol == "Pooled" else {key}
        if (row["mode"] != "retrieval_only" or row["error"] or row["sample_id"] != key
                or q["question"] != question or spec["protocol"] != protocol
                or spec["partition"] != "Smoke" or set(spec["participants"]) != participants
                or row["index_version"] != m["indices"][scope]):
            raise DataError("B04_SCOPE_MISMATCH")
        _validate_ranking(bundle, chunks, row)
        _, packed = _packing(bundle, chunks, row)
        request = packed.request
        body = build_request(request, cfg)
        if (json.loads(body["messages"][1]["content"]) != {"question": question, "evidence": request.context}
                or tuple(packed.mapping) != request.allowed or not packed.mapping
                or any(ref["chunk_id"] not in packed.stats["retrieved"] for ref in packed.mapping.values())):
            raise DataError("UNSAFE_PROJECTION")
        rankings.append(row)
        job = Job(f"{protocol}/{key}", digest([scope, row, packed.mapping]), packed)
        jobs.append(job)
        items.append({"sample_id": key, "scope": scope, "index": row["index_version"],
                      "ranking_sha256": digest(row), "mapping_sha256": digest(packed.mapping),
                      "context_sha256": digest(request.context), "codepoints": len(request.context),
                      "visible": len(packed.mapping), "request_sha256": digest(body),
                      "byte_bound": input_bound(body), "input_bound": batch_bound(body)})
    return Plan(protocol, bundle, chunks, rankings, jobs, {
        "protocol": protocol, "source": m["run_id"], "source_sha256": expected,
        "seal": seal, "bundle": m["bundle_digest"], "items": items})


def preflight() -> tuple[dict, list[Plan], dict]:
    cfg = b04_config()
    script_bytes(B03_ROOT / "upstream/hotpot")
    _calibration()
    questions = {r["sample_id"]: r["question"] for r in _smoke_file("visible/Smoke/questions.json")}
    _smoke_file("visible/Smoke/documents.json")
    if len(questions) != 20:
        raise DataError("INVALID_MEMBERSHIP")
    plans = [_plan(p, questions) for p in PROTOCOLS]
    requests = {job.key: item["request_sha256"] for plan in plans
                for job, item in zip(plan.jobs, plan.manifest["items"], strict=True)}
    if (len(requests) != 40 or digest(list(requests.items())) != B04_SCOPE
            or next(iter(requests.values())) != B03_REQUEST or upper_bound(cfg.llm)[0] != 2570):
        raise DataError("INVALID_BATCH_SCOPE")
    stamp = code_stamp()
    source = dict(stamp["files"])
    for path in sorted((PROJECT / "configs").glob("*.yaml")):
        source[str(path.relative_to(PROJECT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {"run_id": B04_RUN, "base": BASE, "code_sha256": stamp["code_digest"],
                "source": source, "python": stamp["python"], "frozen": FROZEN,
                "data": APPROVED_MANIFEST, "ranking": CONFIG, "packing": PACKING,
                "prompt": digest(INSTRUCTIONS), "schema": "answer-citations-v1",
                "frame": "b03-full-input+utf8-user+64", "official": UPSTREAM,
                "protocols": {p.protocol: digest(p.manifest) for p in plans},
                "scope": B04_SCOPE, "seconds": B04_SECONDS, "reserve": 2570,
                "planned_tokens": 40 * 2570, "trial_only": True, **cfg.snapshot()}
    return manifest, plans, requests


def report(manifest: dict, plans: list[Plan]) -> dict:
    items = [x for p in plans for x in p.manifest["items"]]
    return {"plan": digest(manifest), "requests": len(items),
            "byte_over": sum(x["byte_bound"] > 2048 for x in items),
            "byte_max": max(x["byte_bound"] for x in items),
            "over": sum(x["input_bound"] > 2048 for x in items),
            "maximum": max(x["input_bound"] for x in items),
            "protocol_max": {p.protocol: max(x["input_bound"] for x in p.manifest["items"])
                             for p in plans},
            "planned_tokens": manifest["planned_tokens"], "budget": manifest["effective_config"]["budget"],
            "peak_concurrency_limit": 10, "rpm": 300, "tpm": 800000,
            "attempt_timeout_seconds": 60, "max_output": 512, "max_input": 2048,
            "planned_nominal_cap_cny": 40 * upper_bound(b04_config().llm)[1] / 1e10,
            "max_nominal_cap_cny": 80 * upper_bound(b04_config().llm)[1] / 1e10,
            "seconds": B04_SECONDS, "calls": 0}


def source_files(manifest: dict) -> dict[str, bytes]:
    files = {}
    for name, checksum in manifest["source"].items():
        path = PROJECT / name
        if (path.is_symlink() or not path.resolve().is_relative_to(PROJECT)
                or hashlib.sha256(raw := path.read_bytes()).hexdigest() != checksum):
            raise DataError("SOURCE_CHANGED")
        files[name] = raw
    return files
