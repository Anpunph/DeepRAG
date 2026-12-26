"""Visible, immutable whole-sentence windows. No source or query membership."""

from dataclasses import dataclass

from deeprag.config import SETTINGS
from deeprag.data.contracts import DataError, digest

NAMESPACE = "hotpotqa/hotpot_qa"
SEGMENTATION = "original-sentences-v1"
WINDOW = "whole-sentences-v1"


def document_id(title: str, sentences: tuple[str, ...]) -> str:
    return digest({"namespace": NAMESPACE, "document_title": title,
                   "sentences_digest": digest(sentences), "segmentation": SEGMENTATION})


@dataclass(frozen=True, slots=True)
class Chunk:
    document_id: str
    document_title: str
    sentence_ids: tuple[int, ...]
    sentences: tuple[str, ...]
    chunk_id: str

    @property
    def text(self) -> str:
        return " ".join((self.document_title, *self.sentences))

    def visible(self) -> dict:
        return {"document_id": self.document_id, "document_title": self.document_title,
                "sentence_ids": self.sentence_ids, "sentences": self.sentences,
                "chunk_id": self.chunk_id}

    @classmethod
    def parse(cls, row: dict) -> "Chunk":
        if set(row) != set(cls.__slots__):
            raise DataError("UNSAFE_CHUNK")
        ids, texts = row["sentence_ids"], row["sentences"]
        if (type(ids) is not list or type(texts) is not list or not ids
                or len(ids) != len(texts) or any(type(i) is not int or i < 0 for i in ids)
                or ids != sorted(set(ids)) or any(type(s) is not str for s in texts)
                or type(row["document_title"]) is not str or not row["document_title"].strip()
                or not valid_id(row["document_id"]) or not valid_id(row["chunk_id"])):
            raise DataError("UNSAFE_CHUNK")
        return cls(row["document_id"], row["document_title"], tuple(ids),
                   tuple(texts), row["chunk_id"])


def valid_id(value: object) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def windows(title: str, sentences: tuple[str, ...], size: int = SETTINGS.chunking.sentences_per_chunk,
            overlap: int = SETTINGS.chunking.overlap,
            hidden: frozenset[int] = frozenset()) -> tuple[Chunk, ...]:
    if (type(size) is not int or type(overlap) is not int or not 0 <= overlap < size
            or any(type(i) is not int or not 0 <= i < len(sentences) for i in hidden)):
        raise DataError("INVALID_WINDOW")
    key = document_id(title, sentences)
    result = []
    for start in range(0, len(sentences), size - overlap):
        stop = min(start + size, len(sentences))
        ids = tuple(i for i in range(start, stop) if i not in hidden)
        if ids:
            spans = [(i, 0, len(sentences[i])) for i in ids]
            identity = {"document_id": key, "version": WINDOW, "size": size,
                        "overlap": overlap, "sentence_ids": ids, "intervals": spans}
            # Masks can make two overlapping source windows look identical.
            # Preserve the original v1 payload for disjoint baseline windows.
            if overlap:
                identity["source_window"] = [start, stop]
            cid = digest(identity)
            result.append(Chunk(key, title, ids, tuple(sentences[i] for i in ids), cid))
        if stop == len(sentences):
            break
    return tuple(result)
