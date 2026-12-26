"""Trusted builder for separate development corpora and private alias tables."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from deeprag.config import SETTINGS
from deeprag.retrieval.chunks import SEGMENTATION, WINDOW, Chunk, document_id, windows

from .build import _prepare, audit_snapshot
from .contracts import DataError, digest
from .freeze import verify_tree
from .models import Document
from .visible import _validate

APPROVED_MANIFEST = "ffb90e0b10135d586745172625e6e5b63f3f2726a3d82c1a84ac1c0005bc69ff"
SIZES = {"Smoke": 20, "Development": 100}
PROTOCOLS = ("Distractor", "Pooled")
RULES = {"segmentation": SEGMENTATION, "dedup": "exact-title-ordered-sentences-v1",
         "window": WINDOW, "size": SETTINGS.chunking.sentences_per_chunk,
         "overlap": SETTINGS.chunking.overlap, "variant": "original"}


@dataclass(frozen=True)
class Item:
    partition: str
    sample_id: str
    question: str
    documents: tuple[Document, ...]
    origin: dict


def verified_inputs(root: Path, policy: Path) -> tuple[dict, dict]:
    """Recompute the A03 tree once. Only export the two allowed views and their private facts."""
    state = {}
    audit = audit_snapshot(root, state, save=False)
    target, plan, files, _ = _prepare(root, audit, policy, SETTINGS.experiment.seed, state)
    if plan["manifest_digest"] != APPROVED_MANIFEST:
        raise DataError("UNAPPROVED_MANIFEST")
    verify_tree(target, files)
    excluded = audit.unresolved[0].sample_id
    seen = {excluded}
    batches = {}
    for name, n in SIZES.items():
        questions = json.loads(files[f"visible/{name}/questions.json"])
        documents = json.loads(files[f"visible/{name}/documents.json"])
        refs = json.loads(files[f"private/{name}/evaluation.json"])
        by_projection = {}
        for doc in documents:
            _validate(doc, "documents")
            by_projection[doc["document_id"]] = Document(
                doc["document_title"], tuple(s["text"] for s in doc["sentences"]))
        items, facts = [], {}
        used = Counter()
        for q, ref in zip(questions, refs, strict=True):
            _validate(q, "questions")
            key = q["sample_id"]
            if key != ref["sample_id"] or key in seen:
                raise DataError("INVALID_MEMBERSHIP")
            seen.add(key)
            used.update(ref["document_ids"])
            docs = tuple(by_projection[p] for p in ref["document_ids"])
            items.append(Item(name, key, q["question"], docs, ref["origin"]))
            facts[key] = ref["gold"]["supporting_facts"]
        if len(items) != n or used != Counter(d["document_id"] for d in documents):
            raise DataError("PROJECTION_MISMATCH")
        batches[name] = items, facts
    return plan["manifest"], batches


@dataclass
class Corpus:
    version: str
    spec: dict
    chunks: dict[str, Chunk]
    aliases: dict[str, list[dict]]
    postings: dict[tuple[str, int], list[str]]
    titles: dict[tuple[str, str], str]

    def locate(self, sample_id: str, title: str, sent_id: int) -> tuple[str, list[str]]:
        doc = self.titles.get((sample_id, title))
        if not doc or type(sent_id) is not int or (doc, sent_id) not in self.postings:
            raise DataError("UNMAPPED_EVIDENCE")
        return doc, self.postings[doc, sent_id]

    def resolve(self, version: str, chunk_id: str, sent_id: int) -> tuple[str, str, list[dict]]:
        if version != self.version or chunk_id not in self.chunks:
            raise DataError("WRONG_SCOPE")
        chunk = self.chunks[chunk_id]
        if type(sent_id) is not int or sent_id not in chunk.sentence_ids:
            raise DataError("UNKNOWN_SENTENCE")
        return (chunk.document_title, chunk.sentences[chunk.sentence_ids.index(sent_id)],
                self.aliases[chunk.document_id])

    def public(self) -> dict:
        return {"corpus_version": self.version,
                "chunks": [c.visible() for c in self.chunks.values()]}


def build_scope(partition: str, protocol: str, items: list[Item], *,
                overlap: int = SETTINGS.chunking.overlap,
                hidden: dict[str, frozenset[int]] | None = None) -> Corpus:
    if partition not in SIZES or protocol not in PROTOCOLS:
        raise DataError("ACCESS_DENIED")
    if any(x.partition != partition for x in items):
        raise DataError("PARTITION_MISMATCH")
    if not items or (protocol == "Distractor" and len(items) != 1):
        raise DataError("INVALID_SCOPE")
    hidden = hidden or {}
    by_id, titles, chunks = {}, {}, {}
    aliases, postings = defaultdict(list), defaultdict(list)
    ordered = sorted(items, key=lambda x: x.sample_id)
    if len({i.sample_id for i in ordered}) != len(items):
        raise DataError("DUPLICATE_ID")
    for item in ordered:
        for pos, doc in enumerate(item.documents):
            title = doc.document_title
            key = document_id(title, doc.sentences)
            if (item.sample_id, title) in titles:
                raise DataError("AMBIGUOUS_TITLE")
            titles[item.sample_id, title] = key
            if by_id.setdefault(key, doc) != doc:
                raise DataError("DOCUMENT_COLLISION")
            aliases[key].append({"sample_id": item.sample_id, "position": pos,
                                 "origin": item.origin, "projection_id": digest(doc.content())})
    if hidden.keys() - by_id.keys():
        raise DataError("UNKNOWN_DOCUMENT")
    for key, doc in sorted(by_id.items()):
        for c in windows(doc.document_title, doc.sentences, RULES["size"], overlap,
                         hidden.get(key, frozenset())):
            if c.chunk_id in chunks:
                raise DataError("CHUNK_COLLISION")
            chunks[c.chunk_id] = c
            for i in c.sentence_ids:
                postings[key, i].append(c.chunk_id)
    chunks = dict(sorted(chunks.items()))
    spec = {"protocol": protocol, "partition": partition,
            "participants": [x.sample_id for x in ordered],
            "content": digest([(x.sample_id, x.question) for x in ordered]),
            "documents": sorted(by_id), "chunks": sorted(chunks),
            "rules": {**RULES, "overlap": overlap,
                      "variant": {k: sorted(v) for k, v in hidden.items()} or "original"}}
    scope = Corpus(digest(spec), spec, chunks, dict(aliases), dict(postings), titles)
    # Check every occurrence, not just a representative of a deduplicated document.
    for item in items:
        for pos, doc in enumerate(item.documents):
            key = titles[item.sample_id, doc.document_title]
            for i, text in enumerate(doc.sentences):
                if i in hidden.get(key, ()):
                    if (key, i) in postings:
                        raise DataError("HIDDEN_SENTENCE")
                    continue
                _, ids = scope.locate(item.sample_id, doc.document_title, i)
                for cid in ids:
                    title, restored, sources = scope.resolve(scope.version, cid, i)
                    if ((title, restored) != (doc.document_title, text)
                            or not any(a["sample_id"] == item.sample_id and a["position"] == pos
                                       and a["origin"] == item.origin for a in sources)):
                        raise DataError("ROUND_TRIP_FAILED")
    return scope
