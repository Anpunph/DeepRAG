"""Mixed input adapters and offline scoring of separately sealed artifacts."""
import argparse
import json
from pathlib import Path

from deeprag.config import B03_ROOT
from deeprag.data.contracts import DataError, canonical, outside_repo
from deeprag.data.mixed_freeze import load_inputs, load_references
from deeprag.evaluation.routing import load_report

FROZEN = B03_ROOT / "acceptance/mixed-v1/frozen"
VISIBLE_DIGEST = "6d21fbf4b0e027f872e800ba85bd40876cad0da9b82a415c17302881143c4e1e"
MANIFEST_DIGEST = "08191c0c3b778b64cde2cddd48136df933b198beb3fb6bee1bf81e3d97e4324f"


def live_inputs():
    """The public projection alone defines the live cohort and shared corpus."""
    return load_inputs(FROZEN / "visible.json", VISIBLE_DIGEST)


def mock_cases(inputs):
    """Build disposable exact indices on Linux, using only the public projection."""
    from dataclasses import replace

    import numpy as np

    from deeprag.multihop import Exact, Resources, Trial, profile, scope_for
    from deeprag.retrieval.dense import DIM, DenseIndex

    space = replace(profile(), version="p306-mock-v1").space
    cases = []
    for item, chunks in inputs:
        scope = scope_for("Mixed", "Mixed", item.sample_id, chunks)
        index = DenseIndex(scope.identity, chunks, np.eye(len(chunks), DIM, dtype="<f4"), space)
        trial = Trial(item, scope, "e4_natural", index.version)
        res = Resources(index, Exact(), lambda q: len(q.split()) + 2,
                        lambda q, passage: len(q.split()) + len(passage.split()) + 4)
        cases.append((trial, res))
    return cases


async def mock_bundle(inputs, run, comparison, transport):
    """Keep the Linux runner and the trusted scorer on opposite sides of the saved bundle."""
    from deeprag.multihop import Budget
    from deeprag.multihop.experiment import experiment, schedule

    arms = schedule("Mixed", "Mixed", comparison)
    ids = [item.sample_id for item, _ in inputs]
    return await experiment(run, mock_cases(inputs), ids, comparison,
                            Budget.synthetic(len(arms) * len(ids)), mock=transport)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("manifest_digest")
    parser.add_argument("bundle", type=Path)
    parser.add_argument("checksum")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    refs = load_references(args.frozen, args.manifest_digest)
    report = load_report(args.bundle, args.checksum, refs)
    report["manifest_digest"] = args.manifest_digest
    with outside_repo(args.output).open("xb") as f:
        f.write(canonical(report))
    summary = {a: {k: v for k, v in arm.items() if k not in ("by_task", "rows", "costs")}
               for a, arm in report["arms"].items()}
    if "paired" in report:
        summary["paired"] = report["paired"]
    print(json.dumps(summary))


if __name__ == "__main__":
    try:
        main()
    except (DataError, OSError) as exc:
        raise SystemExit(exc.code if isinstance(exc, DataError) else "MIXED_IO_ERROR") from None
