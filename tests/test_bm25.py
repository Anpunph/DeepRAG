import math

import pytest

from deeprag.data.contracts import DataError, digest
from deeprag.experiments.benchmark import measure
from deeprag.retrieval.bm25 import BM25Index, tokenize
from deeprag.retrieval.chunks import windows


def test_ranking_idf_and_reuse():
    chunks = tuple(windows("Toy", (s,))[0] for s in ("rare", "blue", "red"))
    local = BM25Index(digest(1), chunks)
    pool = BM25Index(digest(2), chunks + windows("New", ("green",)))
    backend = local.backend
    assert local.backend.idf["rare"] == pytest.approx(math.log(2.5 / 1.5))
    assert pool.backend.idf["rare"] == pytest.approx(math.log(3.5 / 1.5))
    assert local.version != pool.version
    assert local.search("green", 1) == [] and pool.search("green", 1)
    rare, = local.search("Rare!", 99)
    assert rare.chunk_id == chunks[0].chunk_id and rare.document_id == chunks[0].document_id
    assert rare.rank == 1 and rare.score == pytest.approx(math.log(2.5 / 1.5))
    assert rare.text == "Toy rare" and rare.sentence_ids == (0,)
    assert rare.index_version == local.version
    tied = local.search("toy", 10)
    assert [r.chunk_id for r in tied] == sorted(c.chunk_id for c in chunks)
    assert local.search("toy", 1) == tied[:1]
    assert local.backend is backend
    again = BM25Index(digest(1), tuple(reversed(chunks)))
    assert again.search("Toy", 10) == tied


def test_zero_negative_empty_and_invalid():
    assert tokenize("WHAT's A_B-42!? 2020 AND Straße") == [
        "what", "s", "a", "b", "42", "2020", "and", "strasse"]
    one = windows("toy", ("rare",))
    assert BM25Index(digest(1), one).search("rare", 1)[0].score < 0
    idx = BM25Index(digest(1), one + windows("box", ("red",)))
    assert idx.search("rare", 10)[0].score == 0
    for q in ("", "  ", "??", "absent"):
        assert idx.search(q, 10) == []
    assert BM25Index(digest(1), ()).search("toy", 2) == []
    assert BM25Index(digest(1), windows("!", ("",))).search("word", 2) == []
    assert not idx.search("rare", 0)
    for k in (-1, True, 3.2):
        with pytest.raises(DataError, match="INVALID_K"):
            idx.search("rare", k)
    with pytest.raises(DataError, match="INVALID_QUERY"):
        idx.search(None, 1)
    with pytest.raises(DataError, match="DUPLICATE_CHUNK"):
        BM25Index(digest(1), one + one)


def test_worker_has_only_whitelisted_inputs_and_denies_file_io():
    # Successful startup requires its filesystem probe to fail closed.
    scope = {"corpus_version": digest(1), "chunks": [windows("toy", ("a",))[0].visible()]}
    result = measure(scope, ["toy", "unknown"])
    assert result["rebuild_checked"] == 2
    assert result["rows"][0]["ranking"] and not result["rows"][1]["ranking"]
    assert all(len(row["warm_ns"]) == 3 for row in result["rows"])
    with pytest.raises(DataError, match="WORKER_REJECTED"):
        measure(dict(scope, labels=[]), ["toy"])
