"""The trusted caller selects the contract, never the prediction."""
import math
from dataclasses import dataclass

from deeprag.data.contracts import DataError, digest

SCORE = "score-id-v1"
RERANK = "rerank-order-v1"


@dataclass(frozen=True)
class Parent:
    ordered: tuple[tuple[str, float], ...]
    checksum: str

    def ranks(self) -> dict[str, int]:
        pairs = list(self.ordered)
        validate_order(pairs)
        ranks = {key: rank for rank, (key, _) in enumerate(pairs, 1)}
        if digest(pairs) != self.checksum or len(ranks) != len(pairs):
            raise DataError("INVALID_PARENT")
        return ranks


def validate_order(ranking: list, contract: str = SCORE, parent: Parent | None = None) -> None:
    if any(not isinstance(k, str) or type(v) not in (float, int) or not math.isfinite(v)
           for k, v in ranking):
        raise DataError("INVALID_ORDER")
    if contract == SCORE and parent is None:
        expected = sorted(ranking, key=lambda p: (-p[1], p[0]))
    elif contract == RERANK and parent is not None:
        ranks = parent.ranks()
        if len(ranking) != len(ranks) or {k for k, _ in ranking} != ranks.keys():
            raise DataError("INCOMPLETE_RERANK")
        expected = sorted(ranking, key=lambda p: (-p[1], ranks[p[0]], p[0]))
    else:
        raise DataError("UNKNOWN_ORDER")
    if ranking != expected:
        raise DataError("INVALID_ORDER")
