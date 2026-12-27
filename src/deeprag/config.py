"""One immutable snapshot per process. No environment lookup or credential fields."""

import json
import math
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from datetime import date
from decimal import Decimal
from pathlib import Path

import yaml

from deeprag.data.contracts import DataError, digest

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
PROTOCOL = {"pooled_context": "Pooled", "distractor": "Distractor"}
# One approval, independent of user-editable YAML and run names.
B03_ROOT = Path("/workspace/deeprag-data")
B03_RUN = "b03-smoke-first-distractor-v1"
B03_SAMPLE = "6ddc898e59240994c28145285507afe1718366c00434751fd1b8d6e13ecc9203"
B03_REQUEST = "ee284d80238ebd7ce1f7f19e89bb618fb44f11522447a887e2056467370f7dc6"
B03_PROFILE = "049693560d57d5abad1c8b8dbd3d3829f201369ab95ea9cb40627aa23c200fbb"
B04_RUN = "b04-e1-smoke-paired-v1"
B04_PROFILE = "979aa5ec0e2d710957db91a79ce36111881d8df8e196d7feb9127cf0694334c1"
# Ordered digest of (protocol/sample_id, canonical request SHA-256), never a YAML override.
B04_SCOPE = "62d468ac25ae51ea92f7a8fd013357e70bcb9256378b9d6440019bcaac6102c3"
B04_SECONDS = 900
# Trust anchors, independent of the selected values in YAML.
TRUST = {
    "llm": ("dashscope", "https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1",
            "qwen3.8-flash", "RAG_LLM_API_KEY"),
    "embedding": ("siliconflow", "https://api.siliconflow.cn/v1", "BAAI/bge-m3", "EMBEDDING_API_KEY"),
    "reranker": ("siliconflow", "https://api.siliconflow.cn/v1", "BAAI/bge-reranker-v2-m3",
                 "RERANKER_API_KEY"),
}


@dataclass(frozen=True)
class Prices:
    as_of: str
    input: float
    cached: float
    model: str
    output: float


@dataclass(frozen=True)
class Service:
    provider: str
    base_url: str
    model: str
    api_key_env: str
    concurrency: int

    def verify(self, role: str) -> None:
        expected = TRUST.get(role)
        # A compatible alternate can be explicitly selected for simulations only.
        if role == "llm" and self.model == "qwen3.7-flash":
            expected = (*expected[:2], self.model, expected[3])
        if (self.provider, self.base_url, self.model, self.api_key_env) != expected:
            raise DataError("UNTRUSTED_SERVICE")


@dataclass(frozen=True)
class LLM(Service):
    enable_thinking: bool
    max_tokens: int
    max_input_tokens: int
    rpm: int
    tpm: int
    timeout_seconds: int
    max_retries: int
    prices_cny_per_million: Prices

    @property
    def reserved_output(self) -> int:
        # Chat API permits a deviation of up to ten tokens from max_completion_tokens.
        return self.max_tokens + 10


@dataclass(frozen=True)
class Planned(Service):
    batch_size: int


@dataclass(frozen=True)
class Embedding(Planned):
    dimension: int


@dataclass(frozen=True)
class Chunking:
    sentences_per_chunk: int
    overlap: int
    preserve_sentence_ids: bool


@dataclass(frozen=True)
class BM25:
    k1: float
    b: float
    epsilon: float


@dataclass(frozen=True)
class Retrieval:
    strategy: str
    top_k: int


@dataclass(frozen=True)
class Context:
    budget: int
    budget_unit: str


@dataclass(frozen=True)
class Experiment:
    mode: str
    dataset: str
    protocol: str
    seed: int


@dataclass(frozen=True)
class Budget:
    max_requests: int
    max_total_tokens: int
    max_cost_cny: float


@dataclass(frozen=True)
class TrialApproval:
    """Operator attestations for the current B03 session. Never loaded from YAML."""

    free_tokens: int
    stop_on_exhaustion: bool
    usage_and_data_authorized: bool
    credential_confirmed: bool

    def check(self) -> None:
        if (type(self.free_tokens) is not int or self.free_tokens < 5140
                or self.stop_on_exhaustion is not True or self.usage_and_data_authorized is not True
                or self.credential_confirmed is not True):
            raise DataError("TRIAL_NOT_CONFIRMED")


@dataclass(frozen=True)
class BatchApproval(TrialApproval):
    def check(self) -> None:
        super().check()
        if self.free_tokens < 205600:
            raise DataError("INSUFFICIENT_TRIAL_BALANCE")


@dataclass(frozen=True)
class Evaluation:
    top_k_values: tuple[int, ...]


@dataclass(frozen=True)
class Output:
    save_predictions: bool
    save_metrics: bool
    save_reasoning: bool


@dataclass(frozen=True)
class Settings:
    llm: LLM
    embedding: Embedding
    reranker: Planned
    chunking: Chunking
    bm25: BM25
    retrieval: Retrieval
    context: Context
    experiment: Experiment
    budget: Budget
    evaluation: Evaluation
    output: Output

    def validate(self) -> None:
        for role in TRUST:
            service = getattr(self, role)
            service.verify(role)
            if not 1 <= service.concurrency <= 128:
                raise DataError("INVALID_CONCURRENCY")
        m, p = self.llm, self.llm.prices_cny_per_million
        if (m.enable_thinking is not False or p.model != m.model or m.max_tokens > 131072
                or not 1 <= m.max_input_tokens <= 991000 or m.max_tokens < 1
                or m.max_input_tokens + m.reserved_output > min(1000000, m.tpm)
                or m.model == "qwen3.7-flash" and m.max_input_tokens > 32000
                or not 1 <= m.rpm <= 1_000_000 or m.tpm > 10**10
                or not 1 <= m.timeout_seconds <= 900 or not 0 <= m.max_retries <= 1
                or self.embedding.dimension != 1024
                or any(not 1 <= x.batch_size <= 1024 for x in (self.embedding, self.reranker))):
            raise DataError("INVALID_MODEL_OPTIONS")
        prices = (p.input, p.cached, p.output)
        if (date.fromisoformat(p.as_of).isoformat() != p.as_of
                or any(not 0 < v <= 10000 or Decimal(str(v)) % Decimal(".0001") for v in prices)):
            raise DataError("INVALID_PRICES")
        c, b, ks = self.chunking, self.bm25, self.evaluation.top_k_values
        if (type(ks) is not tuple or not ks
                or any(type(k) is not int or not 1 <= k <= 1000 for k in ks)
                or tuple(sorted(set(ks))) != ks or not {1, 3, 5, 10}.issubset(ks)):
            raise DataError("INVALID_TOP_K_VALUES")
        if (not 0 <= c.overlap < c.sentences_per_chunk <= 1000 or not c.preserve_sentence_ids
                or not 0 < b.k1 <= 100 or not 0 <= b.b <= 1 or not 0 <= b.epsilon <= 1
                or self.retrieval.strategy != "bm25" or not 1 <= self.retrieval.top_k <= 1000
                or self.context.budget_unit != "unicode_codepoints" or not 1 <= self.context.budget <= 10**6):
            raise DataError("INVALID_RETRIEVAL")
        e, cap = self.experiment, self.budget
        if e.mode == "online":
            if e.protocol == "paired":
                if self.snapshot()["effective_config_sha256"] != B04_PROFILE:
                    raise DataError("B04_PROFILE_MISMATCH")
            elif self.snapshot()["effective_config_sha256"] != B03_PROFILE:
                raise DataError("B03_PROFILE_MISMATCH")
            return
        if (e.mode not in ("mock", "retrieval_only") or e.protocol not in PROTOCOL
                or e.dataset != "smoke" or e.seed != 42 or self.output != Output(True, True, False)
                or not 0 <= cap.max_requests <= 10**6 or not 0 <= cap.max_total_tokens <= 10**12
                or not 0 <= cap.max_cost_cny <= 10**6):
            raise DataError("INVALID_EXPERIMENT")

    def offline(self, mode: str, protocol: str) -> "Settings":
        name = next((k for k, v in PROTOCOL.items() if v == protocol), None)
        if name is None or mode not in ("mock", "retrieval_only"):
            raise DataError("INVALID_EXPERIMENT")
        return replace(self, experiment=replace(self.experiment, mode=mode, protocol=name),
                       budget=Budget(0, 0, 0.0))

    def snapshot(self) -> dict:
        public = asdict(self)
        public["evaluation"]["top_k_values"] = list(self.evaluation.top_k_values)
        return {"effective_config": public, "effective_config_sha256": digest(public)}


class _Strict(yaml.SafeLoader):
    def compose_node(self, parent, index):
        if self.peek_event().anchor or self.peek_event().tag:
            raise DataError("INVALID_YAML")
        return super().compose_node(parent, index)

    def construct_mapping(self, node, deep=False):
        result = {}
        for k, v in node.value:
            key = self.construct_object(k, deep=deep)
            if type(key) is not str or key in result:
                raise DataError("INVALID_CONFIG_KEY")
            result[key] = self.construct_object(v, deep=deep)
        return result


def _decode(kind: type, obj: object) -> object:
    if is_dataclass(kind):
        if type(obj) is not dict or set(obj) != {f.name for f in fields(kind)}:
            raise DataError("CONFIG_FIELDS")
        return kind(**{f.name: _decode(f.type, obj[f.name]) for f in fields(kind)})
    if kind == tuple[int, ...]:
        if type(obj) is not list:
            raise DataError("INVALID_TOP_K_VALUES")
        return tuple(obj)  # Settings.validate checks each element before sorting or comparing.
    if kind is float and type(obj) in (float, int) and math.isfinite(obj):
        return float(obj)
    if kind in (str, int, bool) and type(obj) is kind:
        return obj
    raise DataError("CONFIG_TYPE")


def load_config(folder: Path = CONFIGS) -> Settings:
    sections = {"models": {"llm", "embedding", "reranker"},
                "retrieval": {"chunking", "bm25", "retrieval", "context"},
                "experiment": {"experiment", "budget", "evaluation", "output"}}
    raw = {}
    try:
        for name, required in sections.items():
            path = folder / f"{name}.yaml"
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
                raise DataError("INVALID_CONFIG_FILE")
            doc = yaml.load(path.read_text(encoding="utf-8"), Loader=_Strict)
            if type(doc) is not dict or set(doc) != required:
                raise DataError("CONFIG_SECTIONS")
            raw.update(doc)
        settings = _decode(Settings, raw)
        if settings.experiment.mode == "online":
            raise DataError("ONLINE_NOT_AUTHORIZED")
        settings.validate()
        return settings
    except (OSError, ValueError, OverflowError, RecursionError, yaml.YAMLError):
        raise DataError("INVALID_CONFIG") from None


SETTINGS = load_config()


def b03_config() -> Settings:
    """Only the pre-approved overrides. max_cost_cny caps paid, not nominal, CNY."""
    config = replace(SETTINGS, llm=replace(SETTINGS.llm, concurrency=1),
                     experiment=replace(SETTINGS.experiment, mode="online", protocol="distractor"),
                     budget=Budget(2, 5140, 0.0))
    config.validate()
    return config


def b04_config() -> Settings:
    config = replace(SETTINGS, experiment=replace(SETTINGS.experiment, mode="online", protocol="paired"),
                     budget=Budget(80, 205600, 0.0))
    config.validate()
    return config


if __name__ == "__main__":
    print(json.dumps(SETTINGS.snapshot(), sort_keys=True, indent=2))


@dataclass(frozen=True)
class DensePlan:
    strategy: str
    mode: str
    depth: int
    metric: str
    index: str
    rpm: int
    tpm: int
    max_requests: int
    max_total_tokens: int
    timeout_seconds: int
    deadline_seconds: int
    max_retries: int
    max_cost_cny: int


def dense_plan(folder: Path = CONFIGS) -> DensePlan:
    """Separate schema so the frozen Phase 1 profiles retain their byte identity."""
    path = folder / "dense.yaml"
    try:
        if path.is_symlink() or path.stat().st_size > 65536:
            raise DataError("INVALID_CONFIG_FILE")
        plan = _decode(DensePlan, yaml.load(path.read_text(encoding="utf-8"), Loader=_Strict))
    except (OSError, ValueError, RecursionError, yaml.YAMLError):
        raise DataError("INVALID_CONFIG") from None
    if (plan.strategy != "dense" or plan.mode != "retrieval_only" or plan.depth != 50
            or plan.metric != "COSINE" or plan.index != "FLAT" or plan.max_cost_cny != 0
            or not 1 <= plan.rpm <= 120 or not 1 <= plan.tpm <= 200000
            or not 1 <= plan.max_requests <= 400 or not 1 <= plan.max_total_tokens <= 400000
            or not 1 <= plan.timeout_seconds <= 60 or not 1 <= plan.deadline_seconds <= 1800
            or not 0 <= plan.max_retries <= 1 or SETTINGS.embedding.concurrency > 4
            or SETTINGS.embedding.batch_size > 32):
        raise DataError("INVALID_DENSE_PLAN")
    return plan


@dataclass(frozen=True)
class HybridPlan:
    mode: str
    bm25_depth: int
    dense_depth: int
    rrf_k: int
    pool_size: int
    top_k: int
    batch_size: int
    concurrency: int
    rpm: int
    tpm: int
    spacing_ms: int
    max_requests: int
    max_total_tokens: int
    timeout_seconds: int
    deadline_seconds: int
    max_retries: int
    max_cost_cny: int


def hybrid_plan(folder: Path = CONFIGS) -> HybridPlan:
    path = folder / "hybrid.yaml"
    try:
        if path.is_symlink() or path.stat().st_size > 65536:
            raise DataError("INVALID_CONFIG_FILE")
        p = _decode(HybridPlan, yaml.load(path.read_text(encoding="utf-8"), Loader=_Strict))
    except (OSError, ValueError, RecursionError, yaml.YAMLError):
        raise DataError("INVALID_CONFIG") from None
    if (p.mode != "retrieval_only" or (p.bm25_depth, p.dense_depth, p.rrf_k, p.pool_size,
                                      p.top_k, p.batch_size) != (50, 50, 60, 50, 10, 50)
            or not 1 <= p.concurrency <= 4 or not 1 <= p.rpm <= 120 or not 1 <= p.tpm <= 200000
            or not 0 <= p.spacing_ms <= 60000 or not 1 <= p.max_requests <= 300
            or not 1 <= p.max_total_tokens <= 1000000 or not 1 <= p.timeout_seconds <= 60
            or not 1 <= p.deadline_seconds <= 1800 or not 0 <= p.max_retries <= 1
            or p.max_cost_cny != 0):
        raise DataError("INVALID_HYBRID_PLAN")
    return p
