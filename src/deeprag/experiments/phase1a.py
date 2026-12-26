"""CLI for independently sealed Smoke retrieval and deterministic Mock experiments."""

import argparse
import json
import os
from pathlib import Path

from deeprag.config import PROTOCOL, SETTINGS
from deeprag.data.contracts import DataError, outside_repo
from deeprag.data.corpus import PROTOCOLS

from .benchmark import code_stamp
from .flow import resume, source_rows, validate_records
from .ledger import Ledger, exclusive, read_json
from .scoring import check_scores, score
from .smoke import MODES, check_output, create, inputs, path_for


def action(root: Path, run_id: str, command: str, *, mode: str | None = None,
           protocol: str | None = None, source: str | None = None, limit: int | None = None) -> dict:
    root = outside_repo(root)
    folder = path_for(root, run_id)
    if command not in ("new", "resume", "score", "replay", "status"):
        raise DataError("INVALID_COMMAND")
    if limit is not None and (command not in ("new", "resume") or limit < 1):
        raise DataError("INVALID_LIMIT")
    if command == "new":
        defaults = SETTINGS.experiment
        create(root, run_id, mode or defaults.mode, protocol or PROTOCOL[defaults.protocol], source)
    with exclusive(folder):
        saved = read_json(folder / "manifest.json")
        config = saved["config"]
        mode = mode or config["mode"]
        protocol = protocol or config["protocol"]
        if source and source != (saved["source"] or {}).get("run_id"):
            raise DataError("WRONG_SOURCE")
        manifest, bundle = inputs(root, folder, mode, protocol)
        if command == "resume" and manifest["code"]["commit"] != code_stamp()["commit"]:
            raise DataError("GIT_BASE_CHANGED")
        upstream = source_rows(root, manifest, bundle)
        ledger = Ledger(folder, manifest)
        validate_records(ledger, bundle, mode, upstream)
        check_output(ledger)
        check_scores(ledger)
        summary = {"run_id": run_id, "mode": mode, "protocol": protocol}
        if command in ("new", "resume"):
            resume(ledger, bundle, mode, upstream, limit)
        if command in ("score", "replay"):
            summary.update(score(root, ledger, bundle, mode, command == "replay"))
        return {**summary, **ledger.status()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["new", "resume", "score", "replay", "status"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--protocol", choices=PROTOCOLS)
    parser.add_argument("--source", help="Sealed retrieval_only run for Mock")
    parser.add_argument("--limit", type=int, help="Pause after this many new terminal rows")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        result = action(**vars(args))
    except DataError as exc:
        print(json.dumps({"error": exc.code}))
        return 1
    except (KeyError, OSError, TypeError, ValueError, IndexError, RecursionError):
        print('{"error":"INVALID_ARTIFACT_OR_IO"}')
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
