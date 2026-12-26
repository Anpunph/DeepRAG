"""Offline, trusted A04 checks. Never print original records or membership lists."""

import pytest

from deeprag.data.corpus import SIZES, build_scope, verified_inputs
from deeprag.evaluation.retrieval import reference
from deeprag.experiments.benchmark import _labels
from deeprag.experiments.retrieval import POLICY
from deeprag.retrieval.bm25 import BM25Index
from deeprag.retrieval.chunks import document_id

pytestmark = pytest.mark.real


def test_real_scopes_and_reversible_evidence(real_root):
    manifest, batches = verified_inputs(real_root, POLICY)
    assert list(batches) == ["Smoke", "Development"]
    assert manifest["admission"]["approved_quarantined_records"] == 1
    seen = set()
    for name, (items, facts) in batches.items():
        assert len(items) == len(facts) == SIZES[name]
        assert not seen.intersection(facts)
        seen.update(facts)
        pool = build_scope(name, "Pooled", items)
        again = build_scope(name, "Pooled", list(reversed(items)))
        assert pool.version == again.version and list(pool.chunks) == list(again.chunks)
        union = set()
        for item in items:
            single = build_scope(name, "Distractor", [item])
            allowed = {document_id(d.document_title, d.sentences) for d in item.documents}
            union.update(allowed)
            assert set(single.aliases) == allowed
            assert all(c.document_id in allowed for c in single.chunks.values())
            assert set(single.chunks) <= set(pool.chunks)
            labels = facts[item.sample_id]
            for scope in (single, pool):
                ref = reference(_labels(item, scope, labels), scope.aliases)
                assert len(ref.sentences) == len(set(map(tuple, labels)))
                assert ref.chunks <= set(scope.chunks)
        assert union == set(pool.aliases)
        assert sum(len(a) for a in pool.aliases.values()) == sum(len(i.documents) for i in items)
        if name == "Smoke":
            q = items[0].question
            first = BM25Index(pool.version, tuple(pool.chunks.values())).search(q, 10)
            other = BM25Index(again.version, tuple(again.chunks.values())).search(q, 10)
            assert len(first) > 0 and first == other
