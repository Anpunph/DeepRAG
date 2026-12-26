"""Trusted HotpotQA export, independent diagnostics and pinned script execution."""

import ast
import hashlib
import json
import math
import re
import string
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from deeprag.data.contracts import DataError, canonical, digest, sample_id
from deeprag.retrieval.chunks import Chunk

SCRIPT = "hotpot_evaluate_v1.py"
COMMIT = "3635853403a8735609ee997664e1528f4480762a"
UPSTREAM = {
    "source": f"https://raw.githubusercontent.com/hotpotqa/hotpot/{COMMIT}/{SCRIPT}",
    "commit": COMMIT, "license": "Apache-2.0",
    "sha256": "d35fc91a6db21d791dbdda11daf3856e9359f5701d54e3eefba20d88fecc02c0",
    "license_sha256": "9c264489d021e5905c0544f75e292c63f78dca56acd2aec395dd36dcc41940c7",
}
TOLERANCE = 1e-8
FIELDS = tuple(prefix + name for prefix in ("", "sp_", "joint_")
               for name in ("em", "f1", "prec", "recall"))


def script_bytes(folder: Path) -> bytes:
    for name, field in (("LICENSE.txt", "license_sha256"), (SCRIPT, "sha256")):
        path = folder / name
        if not path.is_file() or path.is_symlink():
            raise DataError("SCORER_UNAVAILABLE")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != UPSTREAM[field]:
            raise DataError("SCORER_DIGEST")
    return raw


def parse_metrics(stdout: str) -> dict:
    try:
        node = ast.parse(stdout.strip().splitlines()[-1], mode="eval").body
        if not isinstance(node, ast.Dict) or len(node.keys) != len(FIELDS):
            raise ValueError
        values = ast.literal_eval(node)
        if set(values) != set(FIELDS) or any(
                type(x) not in (int, float) or not 0 <= x <= 1 for x in values.values()):
            raise ValueError
        return values
    except (SyntaxError, ValueError, TypeError, IndexError, RecursionError):
        raise DataError("SCORER_OUTPUT") from None


def execute(folder: Path, prediction: dict, gold: list[dict]) -> dict:
    """Keep failures as evidence. The caller must reject any non-null error."""
    script = script_bytes(folder)
    result = {"upstream": UPSTREAM, "prediction_digest": digest(prediction),
              "gold_digest": digest(gold), "error": None, "metrics": None}
    with tempfile.TemporaryDirectory(prefix="hotpot-score-") as temp:
        work = Path(temp)
        (work / SCRIPT).write_bytes(script)
        (work / "pred.json").write_bytes(canonical(prediction))
        (work / "gold.json").write_bytes(canonical(gold))
        try:
            process = subprocess.run(
                [sys.executable, "-I", "-B", SCRIPT, "pred.json", "gold.json"],
                cwd=work, env={"LC_ALL": "C.UTF-8"}, stdin=subprocess.DEVNULL,
                capture_output=True, timeout=30)
            code, out, err = process.returncode, process.stdout, process.stderr
        except subprocess.TimeoutExpired as exc:
            code, out, err = None, exc.stdout or b"", exc.stderr or b""
            result["error"] = "SCORER_TIMEOUT"
    stdout = out.decode("utf-8", errors="replace")
    result.update(returncode=code, stdout=stdout, stderr=err.decode("utf-8", errors="replace"),
                  warnings=[s for s in stdout.splitlines() if s.startswith("missing ")])
    if code:
        result["error"] = "SCORER_EXIT"
    elif code == 0:
        try:
            result["metrics"] = parse_metrics(stdout)
        except DataError as exc:
            result["error"] = exc.code
    return result


def _words(text: str) -> list[str]:
    cleaned = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(?:a|an|the)\b", " ", cleaned).split()


def _pr(matches: int, predicted: int, expected: int) -> tuple[float, float]:
    return (matches / predicted if predicted else 0., matches / expected if expected else 0.)


def _metrics(em: bool, p: float, r: float) -> tuple:
    return float(em), (2 * p * r / (p + r) if p + r else 0.), p, r


def diagnose(prediction: dict, gold: list[dict]) -> dict:
    """Independent per-question check only. Never substituted for official output."""
    if not gold or len({x["_id"] for x in gold}) != len(gold):
        raise DataError("INVALID_GOLD_IDS")
    rows = []
    for item in gold:
        key = item["_id"]
        answer = evidence = (0., 0., 0., 0.)
        if key in prediction["answer"]:
            x, y = _words(prediction["answer"][key]), _words(item["answer"])
            special = {"yes", "no", "noanswer"}
            matches = sum((Counter(x) & Counter(y)).values())
            if x != y and {" ".join(x), " ".join(y)} & special:
                matches = 0
            answer = _metrics(x == y, *_pr(matches, len(x), len(y)))
        if key in prediction["sp"]:
            x = set(map(tuple, prediction["sp"][key]))
            y = set(map(tuple, item["supporting_facts"]))
            evidence = _metrics(x == y, *_pr(len(x & y), len(x), len(y)))
        joint = _metrics(bool(answer[0] and evidence[0]), answer[2] * evidence[2],
                         answer[3] * evidence[3])
        rows.append(dict(zip(FIELDS, answer + evidence + joint, strict=True)))
    return {"n": len(rows), "rows": rows,
            "macro": {f: math.fsum(row[f] for row in rows) / len(rows) for f in FIELDS}}


def _resolve(ref: dict, catalog: dict[str, Chunk]) -> tuple[str, int] | None:
    if not isinstance(ref, dict) or type(ref.get("chunk_id")) is not str:
        return None
    chunk = catalog.get(ref["chunk_id"])
    number = ref.get("sent_id")
    if (chunk is None or chunk.document_id != ref.get("document_id")
            or chunk.document_title != ref.get("title") or not chunk.document_title.strip()
            or type(number) is not int or number < 0 or number not in chunk.sentence_ids):
        return None
    return chunk.document_title, number


def export(rows: list[dict], predictions: list[dict], maps: dict, catalogs: dict
           ) -> tuple[dict, list, list]:
    """Only the scoring process has raw IDs. No partial credit by repairing citations."""
    expected = {r["sample_id"] for r in rows}
    if (not rows or len(expected) != len(rows)
            or len({r["original_id"] for r in rows}) != len(rows)
            or any(sample_id(r["original_id"]) != r["sample_id"] for r in rows)):
        raise DataError("INVALID_GOLD_IDS")
    by_id = {p["sample_id"]: p for p in predictions}
    if len(by_id) != len(predictions) or by_id.keys() - expected:
        raise DataError("INVALID_PREDICTION_IDS")
    official = {"answer": {}, "sp": {}}
    gold, diagnostics = [], []
    for row in rows:
        key, original = row["sample_id"], row["original_id"]
        gold.append({"_id": original, "answer": row["gold"]["answer"],
                     "supporting_facts": row["gold"]["supporting_facts"]})
        pred = by_id.get(key, {})
        answer = pred.get("answer")
        if isinstance(answer, str) and answer.strip():
            official["answer"][original] = answer
        raw = pred.get("citations")
        invalid, pairs = [], []
        if isinstance(raw, list):
            for pos, token in enumerate(raw):
                ref = maps[key].get(token) if isinstance(token, str) else None
                pair = _resolve(ref, catalogs[key])
                if pair is None:
                    invalid.append(pos)
                else:
                    pairs.append(pair)
            if not invalid:
                official["sp"][original] = [list(p) for p in dict.fromkeys(pairs)]
        diagnostics.append({"sample_id": key, "raw": raw, "invalid_positions": invalid,
                            "duplicates": len(pairs) - len(set(pairs)),
                            "answer_exported": original in official["answer"],
                            "sp_exported": original in official["sp"]})
    return official, gold, diagnostics
