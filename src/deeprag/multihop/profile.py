"""Only the trusted caller selects a scope and strategy."""
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import yaml

from deeprag.config import CONFIGS, SETTINGS, HybridPlan, _decode, _Strict, hybrid_plan, load_config
from deeprag.data.contracts import DataError, digest
from deeprag.generation.offline import QuestionInput
from deeprag.query.bridge import printable_evidence
from deeprag.query.tasks import PlanRequest, _profiles
from deeprag.retrieval import embedding, rerank
from deeprag.retrieval.chunks import Chunk, valid_id
from deeprag.retrieval.dense import BACKEND, DenseIndex, matrix, sha

ARMS = ("e4_natural", "e5_natural", "e4_equal", "e5_equal")
E5_V2 = ("e5_v2_natural", "e5_v2_equal")
E6_V2 = ("e6_v2_natural", "e6_v2_equal")
ADAPTIVE = ("e6_natural", "e6_equal", *E6_V2)
E7 = {"e7_natural": (50, 50, 50), "e7_equal": (17, 17, 16)}
FEEDBACK_TASKS = ("evidence", "verification", "feedback", "evidence_after",
                  "answer_after", "verification_after")
SERVICES = {"plan": "llm", "bridge": "llm", "answer": "llm",
            "embed": "embedding", "rerank": "reranker", **dict.fromkeys(FEEDBACK_TASKS, "llm")}
PATHS = {"llm": "/chat/completions", "embedding": "/embeddings", "reranker": "/rerank"}


@dataclass(frozen=True)
class Profile:
    version: str
    mode: str
    paid_cny: int
    online_requests: int
    e4_natural: int
    e5_natural: int
    e4_equal: int
    e5_equal: int
    rrf_k: int
    top_k: int
    packing: str
    budget: int
    query_tokens: int
    pair_tokens: int
    timeout_seconds: int
    trial_seconds: int
    max_retries: int
    embedding_revision: str
    rerank_revision: str
    answer_schema: str

    @property
    def e5_raw(self) -> int:
        return self.e5_natural

    def accepts(self, arm: str) -> bool:
        if arm in E7:
            return ((self.mode == "mock" and self.version in ("p303-mock-v1", "p306-mock-v1"))
                    or (self.mode == "online" and self.version == "p306-live-v1"))
        return arm in ARMS or (self.version.startswith("p306-")
                               and arm in (*ADAPTIVE, *E5_V2, "e5_raw"))

    def depth(self, arm: str, hop: int = 1) -> int:
        if not self.accepts(arm):
            raise DataError("INVALID_ARM")
        if arm in E7:
            return E7[arm][hop - 1]
        # All two-hop variants reserve the same depth, even on early exit.
        return getattr(self, arm.replace("e6_", "e5_").replace("e5_v2_", "e5_"))

    def strategy(self, arm: str, hop: int = 1) -> HybridPlan:
        depth = self.depth(arm, hop)
        return replace(hybrid_plan(), mode=self.mode, bm25_depth=depth, dense_depth=depth,
                       pool_size=depth, rrf_k=self.rrf_k, batch_size=depth,
                       max_retries=self.max_retries, timeout_seconds=self.timeout_seconds)

    @property
    def space(self) -> str:
        return digest([self.version, self.embedding_revision, asdict(SETTINGS.embedding),
                       embedding.TOKENIZER, "verbatim-v1", "l2-f32-v1", "document/query"])


def profile(folder: Path = CONFIGS) -> Profile:
    path = folder / "multihop.yaml"
    try:
        if path.is_symlink() or path.stat().st_size > 65536:
            raise DataError("INVALID_CONFIG_FILE")
        p = _decode(Profile, yaml.load(path.read_text("utf-8"), Loader=_Strict))
    except (OSError, ValueError, RecursionError, yaml.YAMLError):
        raise DataError("INVALID_CONFIG") from None
    if (p.version != "p303-mock-v1" or (p.mode, p.paid_cny, p.online_requests) != ("mock", 0, 0)
            or tuple(getattr(p, a) for a in ARMS) != (50, 50, 50, 25)
            or (p.rrf_k, p.top_k, p.packing, p.budget) != (60, 10, "hop-greedy-v2", 1200)
            or (p.query_tokens, p.pair_tokens) != (128, 512)
            or (p.embedding_revision, p.rerank_revision, p.answer_schema) != (
                "synthetic-unit-v1", "synthetic-pairs-v1", "answer-citations-v1")
            or not 0 < p.timeout_seconds <= 60 or p.trial_seconds != 300
            or p.max_retries not in (0, 1)
            or SETTINGS != load_config(folder) or SETTINGS.experiment.mode != "mock"
            or any(asdict(SETTINGS.budget).values()) or SETTINGS.context.budget != p.budget
            or SETTINGS.retrieval.top_k != p.top_k or SETTINGS.llm.enable_thinking
            or SETTINGS.llm.model != "qwen3.8-flash" or SETTINGS.llm.max_tokens != 512):
        raise DataError("OFFLINE_PROFILE")
    return p


def configuration() -> dict:
    p = profile()
    root = Path(__file__).resolve().parents[1]
    sources = {str(path.relative_to(root)): sha(path.read_bytes())
               for path in root.rglob("*.py")}
    return dict(profile=asdict(p), planning=asdict(_profiles(CONFIGS)),
                effective=SETTINGS.snapshot(), parent=asdict(hybrid_plan()), backend=BACKEND,
                rerank_tokenizer=rerank.TOKENIZER, space=p.space, paths=PATHS,
                source=digest(sources), lock=sha((CONFIGS.parent / "uv.lock").read_bytes()))


@dataclass(frozen=True)
class Scope:
    split: str
    protocol: str
    owner: str
    catalog: str

    @property
    def identity(self) -> str:
        return digest(["p303-scope", asdict(self)])


def scope_for(split: str, protocol: str, sample: str, chunks: tuple[Chunk, ...]) -> Scope:
    hotpot = split in ("Smoke", "Development") and protocol in ("Distractor", "Pooled")
    if (not hotpot and (split, protocol) != ("Mixed", "Mixed")
            or not valid_id(sample) or type(chunks) is not tuple):
        raise DataError("WRONG_SCOPE")
    sentences, titles = {}, {}
    for c in chunks:
        if (type(c) is not Chunk or type(c.sentence_ids) is not tuple
                or type(c.sentences) is not tuple):
            raise DataError("UNSAFE_CHUNK")
        Chunk.parse(dict(c.visible(), sentence_ids=list(c.sentence_ids), sentences=list(c.sentences)))
        if titles.setdefault(c.document_id, c.document_title) != c.document_title:
            raise DataError("CONFLICTING_TITLE")
        for n, text in zip(c.sentence_ids, c.sentences, strict=True):
            if sentences.setdefault((c.document_id, n), text) != text:
                raise DataError("CONFLICTING_SENTENCE")
        if any(not printable_evidence(s) or re.search(r"\[S\d+\]", s)
               for s in (c.document_title, *c.sentences)):
            raise DataError("UNSAFE_CHUNK")
    return Scope(split, protocol, "shared" if protocol == "Pooled" else sample,
                 digest([c.visible() for c in chunks]))


@dataclass(frozen=True)
class Trial:
    item: QuestionInput
    scope: Scope
    arm: str
    index: str
    backend: str = "exact"
    meter: str = "synthetic"

    @property
    def key(self) -> str:
        return "/".join((self.scope.protocol, self.item.sample_id, self.arm))

    @property
    def hops(self) -> int:
        if self.arm in E7:
            return 3
        return 2 if self.arm.startswith(("e5_", "e6_")) else 1

    def validate(self, index: DenseIndex, p: Profile) -> None:
        if (type(self.item) is not QuestionInput or type(self.scope) is not Scope
                or self.meter not in ("synthetic", "pinned")
                or self.backend not in ("exact", "lite") or not p.accepts(self.arm)
                or self.scope.protocol == "Mixed" and self.arm not in E7
                and p.version not in ("p306-mock-v1", "p306-live-v1")):
            raise DataError("INVALID_TRIAL")
        PlanRequest(self.item.question)
        if (scope_for(self.scope.split, self.scope.protocol, self.item.sample_id, index.chunks)
                != self.scope or index.scope != self.scope.identity
                or self.index != index.version or digest(index.spec) != self.index
                or index.spec["catalog"] != self.scope.catalog
                or index.spec["scope"] != index.scope or index.spec["backend"] != BACKEND
                or index.catalog != {c.chunk_id: c for c in index.chunks}
                or sha(matrix(index.vectors, len(index.chunks)).tobytes()) != index.spec["vectors"]):
            raise DataError("WRONG_SCOPE")
        if index.spec["model"] != p.space:
            raise DataError("UNPROVEN_SPACE")
