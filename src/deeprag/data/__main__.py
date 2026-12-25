"""Minimal CLI. Only fetch may initiate a network request."""

import argparse
import json
from pathlib import Path

from .build import audit_snapshot, build
from .contracts import DataError, outside_repo
from .snapshot import acquire, location, verify


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["fetch", "verify", "audit", "diagnose", "split"])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--policy", type=Path, help="Candidate JSON for split only")
    args = parser.parse_args()
    result = {}
    try:
        root = outside_repo(args.root)
        if args.command != "split" and args.policy is not None:
            raise DataError("POLICY_NOT_APPLICABLE")
        if args.command == "fetch":
            result = acquire(root)
        elif args.command == "verify":
            result = verify(location(root))
        elif args.command == "audit":
            audit_snapshot(root, result)
            result["policy"] = "absent"
        else:
            if args.command == "split" and args.seed != 42:
                raise DataError("OFFICIAL_SEED_REQUIRED")
            build(root, args.seed, diagnostic=args.command == "diagnose",
                  policy=args.policy, status=result)
        print(json.dumps(result, sort_keys=True))
        return int(args.command == "audit" and bool(result["error_records"]))
    except DataError as exc:
        result["error"] = exc.code
    except (OSError, ValueError):
        result["error"] = "IO_OR_FORMAT_ERROR"
    print(json.dumps(result, sort_keys=True))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
