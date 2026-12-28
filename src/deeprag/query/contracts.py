"""Immutable query projections. No labels, execution privileges or private reasoning."""

from dataclasses import asdict, dataclass

from deeprag.data.contracts import digest
from deeprag.generation.budget import Usage


@dataclass(frozen=True, slots=True)
class Receipt:
    task: str
    profile: str
    request: str
    input_digest: str
    bound: int
    usage: Usage | None
    fault: str | None = None

    @property
    def settled(self) -> bool:
        # Simulation only. An online settlement cannot be inferred from a response.
        return self.fault is None and self.usage is not None


@dataclass(frozen=True, slots=True)
class Anchor:
    id: str
    type: str
    text: str


@dataclass(frozen=True, slots=True)
class Check:
    rule: str
    value: str
    passed: bool


@dataclass(frozen=True, slots=True)
class Step:
    id: int
    depends_on: tuple[int, ...]
    anchor_ids: tuple[str, ...]
    raw: str
    rewrite: str
    slot: str | None
    raw_checks: tuple[Check, ...]
    rewrite_checks: tuple[Check, ...]


@dataclass(frozen=True, slots=True)
class Plan:
    question: str
    receipt: Receipt
    kind: str | None = None
    anchors: tuple[Anchor, ...] = ()
    steps: tuple[Step, ...] = ()
    checks: tuple[Check, ...] = ()
    error: str | None = None

    @property
    def valid(self) -> bool:
        """All proposed texts passed, independently of a usable fallback."""
        return (self.receipt.settled and self.error is None and len(self.steps) == 2
                and all(c.passed for s in self.steps for c in s.raw_checks + s.rewrite_checks))

    @property
    def depth(self) -> int:
        return 0 if self.error else (2 if self.kind == "bridge" else 1)

    @property
    def identity(self) -> str:
        return digest(asdict(self))

    def assigned(self, step: Step) -> tuple[Anchor, ...]:
        return tuple(a for a in self.anchors if a.id in step.anchor_ids)


@dataclass(frozen=True, slots=True)
class Source:
    ref: str
    chunk_id: str
    document_id: str
    sent_id: int
    title: str
    text: str

    @property
    def text_digest(self) -> str:
        return digest(self.text)


@dataclass(frozen=True, slots=True)
class Window:
    plan_id: str
    scope: str
    strategy: str
    query: str
    context: str
    sources: tuple[Source, ...]

    @property
    def identity(self) -> str:
        return digest(["bridge-window-v1", asdict(self)])


@dataclass(frozen=True, slots=True)
class BindingResult:
    window_id: str
    status: str
    reason: str
    receipt: Receipt | None = None
    entity: str | None = None
    relation: str | None = None
    sources: tuple[Source, ...] = ()
    semantic_review: str = "unverified"


@dataclass(frozen=True, slots=True)
class QueryContext:
    plan: Plan
    scope: str
    strategy: str
    visited: tuple[str, ...] = ()
    window: Window | None = None


@dataclass(frozen=True, slots=True)
class QueryDecision:
    query: str | None
    source: str
    path: tuple[str, ...]
    checks: tuple[Check, ...]
    fingerprint: str | None
    dependency_complete: bool
    stop_reason: str | None = None
