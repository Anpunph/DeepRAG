"""Word overlap is a diagnostic only. No stemming, model, postings or retrieval."""
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import fmean

import numpy as np

from deeprag.data.contracts import DataError, digest
from deeprag.generation.offline import Packed
from deeprag.retrieval.bm25 import CONFIG, PARAMETERS, tokenize
from deeprag.retrieval.chunks import Chunk

from .paired import ratio


@dataclass(frozen=True)
class Lexicon:
    idf: dict[str, float]
    high: float | None
    low: float | None


def lexicon(catalog: dict, expected: str) -> Lexicon:
    """BM25Okapi 0.2.2 IDFs in corpus insertion order, without fitting an index."""
    df = Counter()
    for key in sorted(catalog):
        df.update(dict.fromkeys(tokenize(catalog[key].text), 1))
    idf = {k: math.log(len(catalog) - n + .5) - math.log(n + .5) for k, n in df.items()}
    # Deliberately match the library's sequential float accumulation (not math.fsum).
    total = 0.
    for x in idf.values():
        total += x
    eps = PARAMETERS["epsilon"] * (total / len(idf)) if idf else 0.
    idf = {k: x if x >= 0 else eps for k, x in idf.items()}
    if digest(idf) != expected:
        raise DataError("IDF_MISMATCH")
    positive = [x for x in idf.values() if x > 0]
    return Lexicon(idf, float(np.percentile(positive, 75)) if positive else None,
                   float(np.percentile(list(idf.values()), 25)) if idf else None)


def targets(question: str, evidence: list[str], lex: Lexicon) -> dict[str, set]:
    words = set(tokenize(question))
    # Same case-preserving proxies and English question exclusions as paired._signals.
    names = {tuple(tokenize(m)) for m in re.findall(
        r"\b[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)*\b", question)
             if m not in {"What", "When", "Which", "Who", "The", "How", "In", "Are", "Is", "Where"}}
    numbers = set(re.findall(r"\b\d+\b", question))
    return dict(query=words, evidence=set(tokenize(" ".join(evidence))),
                numbers=numbers, years={n for n in numbers if len(n) == 4}, names=names,
                entities={x for x in names if len(x) > 1}, oov=words - lex.idf.keys(),
                high_idf={x for x in words if lex.high is not None and lex.idf.get(x, 0.) >= lex.high})


def coverage(wanted: dict, blocks: list[str]) -> dict:
    sequences = [tokenize(b) for b in blocks]
    words = {w for seq in sequences for w in seq}
    phrases = [" " + " ".join(seq) + " " for seq in sequences]
    result = {}
    for k, terms in wanted.items():
        if k in ("names", "entities"):
            hits = sum(any(" " + " ".join(t) + " " in p for p in phrases) for t in terms)
        else:
            hits = len(terms & words)
        result[k] = dict(hits=hits, total=len(terms), rate=ratio(hits, len(terms)))
    return result


def packed_blocks(catalog: dict, packed: Packed) -> list[str]:
    grouped = defaultdict(list)
    for r in packed.mapping.values():
        c = catalog[r["chunk_id"]]
        grouped[c.chunk_id].append(c.sentences[c.sentence_ids.index(r["sent_id"])])
    return [" ".join([catalog[k].document_title, *texts]) for k, texts in grouped.items()]


def match_type(words: set, chunk: Chunk, lex: Lexicon) -> str:
    common = words.intersection(tokenize(chunk.text))
    if not common:
        return "none"
    if all(w in CONFIG["stopwords"] or lex.low is not None and lex.idf[w] <= lex.low for w in common):
        return "weak"
    return "other"


def aggregate(rows: list[dict]) -> dict:
    """Macro over non-empty targets. Record denominator and individual token counts."""
    summary = {}
    for k in rows[0]:
        rates = [r[k]["rate"] for r in rows if r[k]["rate"] is not None]
        summary[k] = dict(n=len(rates), mean=fmean(rates) if rates else None,
                          hits=sum(r[k]["hits"] for r in rows), total=sum(r[k]["total"] for r in rows))
    return summary
