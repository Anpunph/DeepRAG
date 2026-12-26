"""One reusable BM25Okapi index over one immutable visible scope."""

import math
import re
import unicodedata
from dataclasses import asdict, dataclass
from importlib.metadata import version

from rank_bm25 import BM25Okapi

from deeprag.config import SETTINGS
from deeprag.data.contracts import DataError, digest

from .chunks import Chunk, valid_id

TOKEN = re.compile(r"[^\W_]+")
PARAMETERS = asdict(SETTINGS.bm25)
CONFIG = {"engine": "BM25Okapi", "rank_bm25": version("rank-bm25"),
          "numpy": version("numpy"), "params": PARAMETERS, "unicode": unicodedata.unidata_version,
          "tokenizer": "casefold-alnum-v1", "pattern": TOKEN.pattern, "stopwords": [],
          "input": "title then full sentences separated by spaces", "seed": None,
          "order": "score descending, chunk_id ascending", "match": "term intersection"}


def tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise DataError("INVALID_QUERY")
    return TOKEN.findall(text.casefold())


@dataclass(frozen=True, slots=True)
class Hit:
    document_id: str
    chunk_id: str
    rank: int
    score: float
    corpus_version: str
    index_version: str
    text: str
    sentence_ids: tuple[int, ...]


class BM25Index:
    def __init__(self, corpus_version: str, chunks: tuple[Chunk, ...]) -> None:
        if not valid_id(corpus_version):
            raise DataError("INVALID_VERSION")
        self.scope = corpus_version
        self.chunks = tuple(sorted(chunks, key=lambda c: c.chunk_id))
        if len({c.chunk_id for c in chunks}) != len(chunks):
            raise DataError("DUPLICATE_CHUNK")
        self.version = digest({"corpus": self.scope, "config": CONFIG,
                               "chunks": [c.visible() for c in self.chunks]})
        terms = [tokenize(c.text) for c in self.chunks]
        self.backend = BM25Okapi(terms, **PARAMETERS) if any(terms) else None

    def search(self, query: str, top_k: int) -> list[Hit]:
        if type(top_k) is not int or top_k < 0:
            raise DataError("INVALID_K")
        terms = tokenize(query)
        if not top_k or not terms or self.backend is None:
            return []
        terms = [term for term in terms if term in self.backend.idf]
        if not terms:
            return []
        scores = self.backend.get_scores(terms)
        wanted = set(terms)
        matches = [(float(scores[i]), self.chunks[i]) for i, counts in
                   enumerate(self.backend.doc_freqs) if not wanted.isdisjoint(counts)]
        if any(not math.isfinite(score) for score, _ in matches):
            raise DataError("NONFINITE_SCORE")
        matches.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
        return [Hit(c.document_id, c.chunk_id, rank, score, self.scope, self.version,
                    c.text, c.sentence_ids)
                for rank, (score, c) in enumerate(matches[:top_k], 1)]
