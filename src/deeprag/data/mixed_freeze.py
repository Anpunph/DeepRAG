"""Trusted Mixed preparation. Only the official preflight can release a cohort."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

from . import mixed
from .contracts import DataError, canonical, digest, outside_repo
from .freeze import publish, verify_tree
from .splits import GROUP_VERSION, detect, members

POLICY = Path(__file__).resolve().parents[3] / "policies/quarantine-v1.json"


def overlap(inputs, external: list[tuple[str, str]]) -> dict:
    """Count affected Mixed items, never return reference questions, IDs or split membership."""
    questions = [(item.sample_id, item.question) for item, _ in inputs]
    keys = {k for k, _ in questions}
    if not keys or not external:
        raise DataError("INCOMPLETE_COHORT")
    groups = detect([*questions, *external])

    def cross(pairs):
        return sum((a in keys) != (b in keys) for a, b in pairs)

    affected = 0
    for group in groups.groups:
        ids = group["sample_ids"]
        if len(ids) > 1:
            affected += len(keys.intersection(ids))
    return dict(mixed=len(keys), compared=len(external), group_version=GROUP_VERSION,
                exact=cross(groups.exact), near_only=cross(groups.near - groups.exact),
                affected=affected)


def check(root: Path) -> dict:
    """Trusted builder only. Revalidate the approved seed-42 tree before using membership."""
    from .build import _prepare, audit_snapshot, frozen_path

    if not frozen_path(root, 42).is_dir():
        raise DataError("FROZEN_UNAVAILABLE")
    audit = audit_snapshot(root, save=False)
    path, result, expected, _ = _prepare(root, audit, POLICY, 42, {})
    verify_tree(path, expected)
    parts = result["assignment"]["partitions"]
    required = ("Smoke", "Development", "Final")
    ids = {key for part in parts if part["name"] in required for key in members(part)}
    external = [(r.sample_id, r.question) for r in audit.records if r.sample_id in ids]
    if len(external) != len(ids) or any(not result["counts"].get(name) for name in required):
        raise DataError("INCOMPLETE_COHORT")
    inputs, _ = mixed.synthetic()
    return dict(source=result["manifest_digest"], **overlap(inputs, external))


def review_form() -> dict:
    inputs, _ = mixed.synthetic()
    questions = [asdict(q) for q, _ in inputs]
    visible = dict(questions=questions, documents=mixed.documents())
    return dict(visible=visible, reviewers=0, decisions=[
        dict(sample_id=q["sample_id"], status="pending", reason="", task=None,
             shortest=None, equivalents=[], facts=[], answer=None) for q in questions])


def _label(row: dict) -> mixed.Label:
    if (not isinstance(row["reason"], str) or not row["reason"].strip()
            or row["status"] not in ("approved", "unresolved")):
        raise DataError("REVIEW_REQUIRED")
    task, answer = row["task"], row["answer"]
    if row["status"] == "unresolved":
        if (row["shortest"] is not None or row["equivalents"] != []
                or row["facts"] != [] or answer is not None):
            raise DataError("UNRESOLVED_LABEL")
        return mixed.Label(task, None)
    if task == "transform":
        if answer is not None:
            raise DataError("INVALID_ANSWER")
    elif not isinstance(answer, str) or not answer.strip():
        raise DataError("INVALID_ANSWER")
    if (not isinstance(row["facts"], list) or not isinstance(row["equivalents"], list)
            or any(not isinstance(pair, list) or len(pair) != 2 or type(pair[0]) is not str
                   or type(pair[1]) is not int
                   for pair in [row["shortest"], *row["facts"], *row["equivalents"]])):
        raise DataError("INVALID_REVIEW")
    return mixed.Label(task, tuple(row["shortest"]), tuple(map(tuple, row["facts"])),
                       tuple(map(tuple, row["equivalents"])), answer)


def reviewed(form: dict):
    template = review_form()
    if (not isinstance(form, dict) or form.keys() != template.keys()
            or type(form["reviewers"]) is not int or form["reviewers"] < 1
            or not isinstance(form["decisions"], list)):
        raise DataError("REVIEW_REQUIRED")
    if digest(form["visible"]) != digest(template["visible"]):
        raise DataError("CHANGED_CANDIDATES")
    questions = {q["sample_id"]: q["question"] for q in template["visible"]["questions"]}
    cases = []
    for row in form["decisions"]:
        if not isinstance(row, dict) or row.keys() != template["decisions"][0].keys():
            raise DataError("INVALID_REVIEW")
        key = row["sample_id"]
        if type(key) is not str or key not in questions:
            raise DataError("UNPAIRED_REVIEW")
        question = questions.pop(key)
        if question.startswith("Uppercase: ") != (row["task"] == "transform"):
            raise DataError("INVALID_TRANSFORM")
        cases.append((question, _label(row)))
    if questions:
        raise DataError("INCOMPLETE_COHORT")
    inputs, refs = mixed.build(mixed.documents(), cases)
    if {r.task for r in refs.labels.values()} != set(mixed.TASKS):
        raise DataError("MISSING_TASK")
    return inputs, refs


def _artifacts(form, inputs, refs, audit):
    if audit["affected"] or audit["mixed"] != len(inputs):
        raise DataError("MIXED_OVERLAP")
    assignment = dict(ids=[q.sample_id for q, _ in inputs], catalog=refs.catalog)
    private = dict(reviewers=form["reviewers"], decisions=form["decisions"])
    files = {"visible.json": form["visible"], "private.json": private}
    hashes = {k: digest(v) for k, v in files.items()}
    manifest = dict(version="mixed-v1", split_identity_digest=digest(assignment),
                    dedup=audit, files=hashes)
    meta = dict(manifest=manifest, manifest_digest=digest(manifest),
                assignment=assignment, files=hashes)
    return {name: canonical(value) for name, value in files.items()} | {"manifest.json": canonical(meta)}


def _read(path: Path):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise DataError("DUPLICATE_REVIEW_KEY")
        return obj

    if path.is_symlink() or path.stat().st_size > 1_000_000:
        raise DataError("INVALID_MIXED_FILE")
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    except (ValueError, RecursionError):
        raise DataError("INVALID_MIXED_FILE") from None


def freeze(root: Path, review: Path, target: Path) -> dict:
    form = _read(outside_repo(review))
    inputs, refs = reviewed(form)
    files = _artifacts(form, inputs, refs, check(root))
    publication = publish(target, files)
    meta = json.loads(files["manifest.json"])
    return dict(publication=publication, manifest_digest=meta["manifest_digest"],
                visible_digest=meta["files"]["visible.json"], n=len(inputs),
                unresolved=sum(x.shortest is None for x in refs.labels.values()))


def load_inputs(path: Path, visible_digest: str):
    """Inference side needs only the pinned visible file, never the review directory."""
    view = _read(outside_repo(path))
    if (digest(view) != visible_digest or not isinstance(view, dict)
            or set(view) != {"documents", "questions"}):
        raise DataError("CHANGED_CANDIDATES")
    docs = {title: tuple(lines) for title, lines in view["documents"].items()}
    inputs = mixed.project(docs, [q["question"] for q in view["questions"]])
    if [asdict(q) for q, _ in inputs] != view["questions"]:
        raise DataError("WRONG_SAMPLE")
    return inputs


def load_references(target: Path, manifest_digest: str):
    """Recompute the release against a separately trusted digest, not a self-reported hash."""
    outside_repo(target)
    meta = _read(target / "manifest.json")
    if not isinstance(meta, dict) or digest(meta.get("manifest")) != manifest_digest:
        raise DataError("MANIFEST_CONFLICT")
    private = _read(target / "private.json")
    if not isinstance(private, dict) or set(private) != {"reviewers", "decisions"}:
        raise DataError("INVALID_REVIEW")
    form = dict(visible=_read(target / "visible.json"), **private)
    inputs, refs = reviewed(form)
    expected = _artifacts(form, inputs, refs, meta["manifest"]["dedup"])
    verify_tree(target, expected)
    return refs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("review").add_argument("review", type=Path)
    commands.add_parser("check").add_argument("root", type=Path)
    release = commands.add_parser("freeze")
    release.add_argument("root", type=Path)
    release.add_argument("review", type=Path)
    release.add_argument("target", type=Path)
    verify = commands.add_parser("verify")
    verify.add_argument("target", type=Path)
    verify.add_argument("digest")
    args = parser.parse_args()
    if args.action == "review":
        with outside_repo(args.review).open("x", encoding="utf-8") as f:
            json.dump(review_form(), f, ensure_ascii=False, indent=2)
        return
    if args.action == "check":
        result = check(args.root)
        print(json.dumps(result))
        if result["affected"]:
            raise DataError("MIXED_OVERLAP")
        return
    if args.action == "freeze":
        result = freeze(args.root, args.review, args.target)
    else:
        refs = load_references(args.target, args.digest)
        result = dict(verified=True, n=len(refs.labels), catalog=refs.catalog)
    print(json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except (DataError, OSError) as exc:
        raise SystemExit(exc.code if isinstance(exc, DataError) else "MIXED_IO_ERROR") from None
