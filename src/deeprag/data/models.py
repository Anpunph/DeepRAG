"""Trusted records and explicit one-way projections. Never serialize raw objects for inference."""

from dataclasses import dataclass

from .contracts import DataError, digest, sample_id


@dataclass(frozen=True)
class Origin:
    snapshot: str
    shard: str
    row_index: int
    layout: str


@dataclass(frozen=True)
class Document:
    document_title: str
    sentences: tuple[str, ...]

    def content(self) -> dict:
        return {"document_title": self.document_title, "sentences": self.sentences}

    def visible(self) -> dict:
        return {
            "document_id": digest(self.content()),
            "document_title": self.document_title,
            "sentences": [{"sent_id": i, "text": text}
                          for i, text in enumerate(self.sentences)],
        }


@dataclass(frozen=True)
class Gold:
    answer: str
    supporting_facts: tuple[tuple[str, int], ...]
    type: str
    level: str

    def fields(self) -> dict:
        return {"answer": self.answer, "supporting_facts": self.supporting_facts,
                "type": self.type, "level": self.level}


@dataclass(frozen=True)
class Record:
    origin: Origin
    original_id: str
    question: str
    documents: tuple[Document, ...]
    gold: Gold | None
    normalized: str

    @property
    def sample_id(self) -> str:
        return sample_id(self.original_id)

    def visible_question(self) -> dict:
        return {"sample_id": self.sample_id, "question": self.question}

    def evaluation(self) -> dict:
        return {
            "sample_id": self.sample_id, "original_id": self.original_id,
            "origin": vars(self.origin),
            "document_ids": [digest(d.content()) for d in self.documents],
            "gold": self.gold.fields() if self.gold else None,
        }


def content_digests(records: list[Record]) -> dict:
    ordered = sorted(records, key=lambda r: r.sample_id)
    if len({r.sample_id for r in ordered}) != len(ordered):
        raise DataError("DUPLICATE_ID")
    content = [{**r.visible_question(), "documents": [d.content() for d in r.documents]}
               for r in ordered]
    gold = [{"sample_id": r.sample_id, **r.gold.fields()} for r in ordered if r.gold]
    if gold and len(gold) != len(ordered):
        raise DataError("MIXED_LABEL_MODES")
    return {
        "unlabeled_content_digest": digest({"version": "content-v1", "records": content}),
        "gold_digest": digest({"version": "gold-v1", "records": gold}) if gold else None,
    }
