"""T10–T14, T18–T19. Only synthetic questions."""

import random
from itertools import combinations

import pytest

from deeprag.data.contracts import DataError, digest
from deeprag.data.splits import (
    allocate, components, detect, members, normalize, similar, split, validate,
)


def test_normalization_and_exact_threshold():
    assert normalize("  ＳＴＲＡẞＥ，NOT\t2019！ ") == "strasse not 2019"
    assert normalize("Who in 2019") != normalize("Who in 2018")
    assert normalize("Is A") != normalize("Is not A")
    assert normalize("Alice") != normalize("Bob")
    assert not similar(set(), set())
    tokens = set("abcdefghijklmnopqrst")
    for size in (16, 17, 18):
        assert similar(tokens, set(sorted(tokens)[:size])) == (size >= 17)
    result = detect([("a", "abcdefghijklmnopqrstu"), ("b", "abcdefghijklmnopqrstuvwx"),
                     ("c", "abcdefghijklmnopqrst")])
    assert ("a", "b") in result.near and ("b", "c") not in result.near


def test_prefix_index_matches_brute_force():
    rng = random.Random(123)
    base = "abcdefghijklmnopqrstuvwxyz0123456789"
    samples = ["a", "Ａ!", "b", "short", "short?", "not short", "2001", "2002",
               base[:30], base[:33], base, "aaaaaaa", "aaaaa"]
    for _ in range(35):
        text = "".join(rng.choices("abcdefg 2017", k=rng.randint(8, 100)))
        samples.extend([text, text[:-1], "not " + text, text.replace("7", "8")])
    items = [(f"{i:03d}", q) for i, q in enumerate(samples)]
    exact, near = set(), set()
    for (a, first), (b, second) in combinations(items, 2):
        x, y = normalize(first), normalize(second)
        if x == y:
            exact.add((a, b))
        if min(len(x), len(y)) >= 5:
            left = {x[i:i + 5] for i in range(len(x) - 4)}
            right = {y[i:i + 5] for i in range(len(y) - 4)}
            if 20 * len(left & right) >= 17 * len(left | right):
                near.add((a, b))
    expected = components(dict(items), exact | near)
    for order in (items, list(reversed(items)), rng.sample(items, len(items))):
        result = detect(order)
        assert result.exact == exact and result.near == near and result.groups == expected
        assert ("000", "001") in exact - near
        assert ("008", "010") not in result.near
        assert any({"008", "009", "010"} <= set(g["sample_ids"]) for g in result.groups)
        assert result.stats["transitive_groups"]
    with pytest.raises(DataError, match="EMPTY_NORMALIZED_QUESTION"):
        detect([("id", "…")])


@pytest.mark.parametrize("n,g,accepted,closed", [
    (15, 3, True, False), (18, 2, True, True), (18, 3, True, True),
    (19, 2, True, True), (19, 3, False, True),
])
def test_boundaries(n, g, accepted, closed):
    groups = [{"group_id": str(i), "sample_ids": [f"{i}-{k}" for k in range(size)]}
              for i, size in enumerate([n, g, 1, 1])]
    first, second, *_ = allocate(groups)
    assert (groups[1] in first["groups"]) == accepted
    assert (groups[2] not in first["groups"]) == closed
    if not accepted:
        assert second["groups"][0] == groups[1]
    expected = n + g if accepted else n
    assert len(members(first)) == (expected if closed else 20)


def test_coverage_order_and_intact_components():
    pairs = [(str(i), str(i // 3)) for i in range(690)]
    ids = set(dict(pairs))
    groups = detect(pairs).groups
    first = split(groups, ids)
    assert first == split(list(reversed(groups)), ids)
    partitions = first["partitions"]
    expected = sorted(groups, key=lambda g: (
        digest({"seed": 42, "split_version": "split-v1", "group_id": g["group_id"]}),
        g["group_id"]))
    assert [g for p in partitions for g in p["groups"]] == expected
    for a, b in combinations(partitions, 2):
        assert set(members(a)).isdisjoint(members(b))
        assert {g["group_id"] for g in a["groups"]}.isdisjoint(g["group_id"] for g in b["groups"])
    keys = [key for p in partitions for key in members(p)]
    assert len(keys) == len(ids) and set(keys) == ids
    with pytest.raises(DataError, match="INCOMPLETE_SPLIT"):
        validate(partitions, groups, ids | {"extra"})
    partitions[0]["groups"].append(groups[0])
    with pytest.raises(DataError, match="BROKEN_GROUPS"):
        validate(partitions, groups, ids)


def test_large_component_and_exhaustion():
    grouping = detect([(str(i), "same") for i in range(1001)])
    assert grouping.stats["large_group_warnings"] == [grouping.groups[0]["group_id"]]
    assert [len(members(p)) for p in allocate(grouping.groups)] == [0, 0, 0, 1001]
    assert [len(members(p)) for p in allocate([])] == [0, 0, 0, 0]
