"""Exact character-set similarity, deterministic components and whole-group splits."""

import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import combinations

from .contracts import DataError, digest

GROUP_VERSION = "group-v1"
SPLIT_VERSION = "split-v1"
TARGETS = (20, 100, 500)
NAMES = ("Smoke", "Development", "Final", "Reserve")
Pair = tuple[str, str]


def normalize(question: str) -> str:
    folded = unicodedata.normalize("NFKC", question).casefold()
    return " ".join("".join(" " if unicodedata.category(c).startswith("P") else c
                            for c in folded).split())


def similar(a: set[str], b: set[str]) -> bool:
    intersection = len(a & b)
    union = len(a) + len(b) - intersection
    return union > 0 and 20 * intersection >= 17 * union


def _candidates(grams: dict[str, set[str]]) -> Iterator[Pair]:
    # Any qualifying pair shares at least ceil(17*m/20) tokens of each
    # m-token set. Its first common token in a shared total order must
    # therefore occur in BOTH prefixes (rare tokens first for efficiency).
    frequency = Counter(g for tokens in grams.values() for g in tokens)
    postings = defaultdict(list)
    for key, tokens in sorted(grams.items()):
        prefix_size = len(tokens) - (17 * len(tokens) + 19) // 20 + 1
        prefix = sorted(tokens, key=lambda g: (frequency[g], g))[:prefix_size]
        seen = set()
        for gram in prefix:
            seen.update(postings[gram])
            postings[gram].append(key)
        for prev in sorted(seen):
            yield prev, key


def components(ids: Iterable[str], edges: set[Pair]) -> list[dict]:
    adjacent = {k: set() for k in ids}
    for a, b in edges:
        adjacent[a].add(b)
        adjacent[b].add(a)
    visited = set()
    groups = []
    for key in sorted(adjacent):
        if key in visited:
            continue
        pending = [key]
        members = []
        visited.add(key)
        while pending:
            node = pending.pop()
            members.append(node)
            for neighbor in adjacent[node]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    pending.append(neighbor)
        members.sort()
        group_id = digest({"group_version": GROUP_VERSION, "sample_ids": members})
        groups.append({"group_id": group_id, "sample_ids": members})
    return groups


@dataclass
class Grouping:
    groups: list[dict]
    exact: set[Pair]
    near: set[Pair]
    stats: dict


def detect(questions: Iterable[tuple[str, str]]) -> Grouping:
    return group_normalized((key, normalize(text)) for key, text in questions)


def group_normalized(questions: Iterable[tuple[str, str]]) -> Grouping:
    by_text = defaultdict(list)
    ids = set()
    grams = {}
    for key, text in questions:
        if key in ids:
            raise DataError("DUPLICATE_ID")
        ids.add(key)
        if not text:
            raise DataError("EMPTY_NORMALIZED_QUESTION")
        by_text[text].append(key)
        if len(text) >= 5:
            grams[key] = {text[i:i + 5] for i in range(len(text) - 4)}

    exact = {p for keys in by_text.values() for p in combinations(sorted(keys), 2)}
    near = set()
    candidates = compared = 0
    for a, b in _candidates(grams):
        candidates += 1
        n, m = len(grams[a]), len(grams[b])
        if 20 * min(n, m) < 17 * max(n, m):
            continue
        compared += 1
        if similar(grams[a], grams[b]):
            near.add((a, b))

    edges = exact | near
    groups = components(ids, edges)
    sizes = [len(g["sample_ids"]) for g in groups]
    degree = Counter(key for pair in edges for key in pair)
    transitive = [g["group_id"] for g, size in zip(groups, sizes, strict=True)
                  if any(degree[k] < size - 1 for k in g["sample_ids"])]
    large = [g["group_id"] for g in groups if len(g["sample_ids"]) > TARGETS[0]]
    stats = {
        "exact_groups": sum(len(keys) > 1 for keys in by_text.values()),
        "exact_pairs": len(exact), "near_pairs": len(near),
        "candidate_pairs": candidates, "comparisons": compared,
        "matched_pairs": len(edges), "components": len(groups),
        "max_size": max(sizes, default=0), "sizes": dict(Counter(sizes)),
        "transitive_groups": transitive, "large_group_warnings": large,
    }
    return Grouping(groups, exact, near, stats)


def allocate(ordered: list[dict], targets: tuple[int, int, int] = TARGETS) -> list[dict]:
    partitions = []
    cursor = 0
    for name, target in zip(NAMES[:3], targets, strict=True):
        start, count = cursor, 0
        while cursor < len(ordered) and count < target:
            size = len(ordered[cursor]["sample_ids"])
            after = count + size
            if after > target and after - target > target - count:
                break
            count = after
            cursor += 1
        partitions.append({"name": name, "groups": ordered[start:cursor]})
    partitions.append({"name": NAMES[3], "groups": ordered[cursor:]})
    return partitions


def members(part: dict) -> list[str]:
    return [key for group in part["groups"] for key in group["sample_ids"]]


def validate(partitions: list[dict], groups: list[dict], ids: set[str]) -> None:
    actual = [g for p in partitions for g in p["groups"]]
    keys = [key for p in partitions for key in members(p)]
    if [p["name"] for p in partitions] != list(NAMES):
        raise DataError("INVALID_PARTITIONS")
    if (len(set(g["group_id"] for g in actual)) != len(actual)
            or sorted(actual, key=lambda g: g["group_id"])
            != sorted(groups, key=lambda g: g["group_id"])):
        raise DataError("BROKEN_GROUPS")
    if set(keys) != ids or len(keys) != len(ids):
        raise DataError("INCOMPLETE_SPLIT")


def split(groups: list[dict], ids: set[str], seed: int = 42) -> dict:
    if type(seed) is not int:
        raise DataError("INVALID_SEED")

    def rank(group: dict) -> Pair:
        key = group["group_id"]
        return digest({"seed": seed, "group_id": key, "split_version": SPLIT_VERSION}), key

    partitions = allocate(sorted(groups, key=rank))
    validate(partitions, groups, ids)
    return {"split_version": SPLIT_VERSION, "group_version": GROUP_VERSION,
            "seed": seed, "targets": TARGETS, "partitions": partitions}
