"""Trusted construction of the independent, synthetic Mixed cohort."""
from dataclasses import dataclass

from deeprag.generation.offline import QuestionInput
from deeprag.retrieval.chunks import Chunk, windows

from .contracts import DataError, digest

# First decision and actual retrieval rounds. Multi may stop after one hop.
RoutePath = tuple[str, int]
PATHS = (("direct", 0), ("single", 1), ("multi", 1), ("multi", 2))
TASKS = ("transform", "fact", "comparison", "bridge")


@dataclass(frozen=True)
class Label:
    task: str
    shortest: RoutePath | None  # None means adjudication pending.
    facts: tuple[tuple[str, int], ...] = ()
    equivalents: tuple[RoutePath, ...] = ()
    answer: str | None = None  # Reviewed QA only. Transforms have a deterministic rule.


@dataclass(frozen=True)
class References:
    catalog: str
    labels: dict[str, Label]
    chunks: dict[str, Chunk]


def identity(question: str) -> str:
    return digest(["mixed-synthetic-v1", question])


def project(documents: dict[str, tuple[str, ...]], questions: list[str]):
    """The inference projection never takes annotations as input."""
    chunks = tuple(sorted((c for title, lines in documents.items() for c in windows(title, lines)),
                          key=lambda c: c.chunk_id))
    if not questions:
        raise DataError("INCOMPLETE_COHORT")
    if any(type(q) is not str or not q.strip() for q in questions):
        raise DataError("INVALID_MIXED_CASE")
    items = {identity(q): q for q in questions}
    if len(items) != len(questions):
        raise DataError("DUPLICATE_SAMPLE")
    return tuple((QuestionInput(key, items[key]), chunks) for key in sorted(items))


def build(documents: dict[str, tuple[str, ...]], cases: list[tuple[str, Label]]):
    """Return just (QuestionInput, shared chunks) pairs for inference, and separate gold."""
    inputs = project(documents, [q for q, _ in cases])
    chunks = inputs[0][1]
    visible = {(c.document_title, i) for c in chunks for i in c.sentence_ids}
    labels = {}
    for question, label in cases:
        if label.task not in TASKS:
            raise DataError("INVALID_MIXED_CASE")
        key = identity(question)
        transform = label.task == "transform"
        if transform and (not question.startswith("Uppercase: ")
                          or not question.removeprefix("Uppercase: ").strip()):
            raise DataError("INVALID_TRANSFORM")
        if (any(type(i) is not int or (title, i) not in visible for title, i in label.facts)
                or len(set(label.facts)) != len(label.facts)):
            raise DataError("UNALIGNED_GOLD")
        if label.shortest is None:
            if label.equivalents:
                raise DataError("UNRESOLVED_PATH")
        else:
            paths = (label.shortest, *label.equivalents)
            if any(p not in PATHS or type(p[1]) is not int for p in paths):
                raise DataError("INVALID_PATH")
            if (len(set(paths)) != len(paths) or any(p[1] < label.shortest[1]
                    or (p[1] == 0) != transform for p in paths)):
                raise DataError("INVALID_PATH")
            titles = {title for title, _ in label.facts}
            if (transform and titles or label.task == "fact" and len(titles) != 1
                    or label.task in ("comparison", "bridge") and len(titles) < 2):
                raise DataError("MISSING_EVIDENCE")
        labels[key] = label
    return inputs, References(digest([c.visible() for c in chunks]), labels,
                              {c.chunk_id: c for c in chunks})


def documents():
    return {
        "Copper Jetty": ("Copper Jetty opened in 1986.", "It has four cranes."),
        "Larch Jetty": ("Larch Jetty opened in 1974.", "It has seven cranes."),
        "Pine Jetty": ("Pine Jetty opened in 1962.", "It has five cranes."),
        "Moon Dial": ("Moon Dial was designed by Enid Moss.",),
        "Enid Moss": ("Enid Moss was born in Pelden.",),
        "Paper Tides": ("The author of Paper Tides is Rowan Bell.",),
        "Rowan Bell": ("Rowan Bell studied botany.",),
        "Rowan Quay": ("Rowan Quay was designed by Beck Reed.",),
        "Beck Reed": ("Beck Reed studied music.",),
        "Paper Dial": ("Paper Dial was designed by Enid Grove.",),
        "Enid Grove": ("Enid Grove was born in Delwyn.",),
        "Moon Tides": ("The author of Moon Tides is Beck Bell.",),
        "Beck Bell": ("Beck Bell studied astronomy.",),
    }


def synthetic():
    """Two examples per task. Every question sees the same corpus, including distractors."""
    direct = Label("transform", ("direct", 0))
    # Both names are explicit. Joint lookup and decomposed lookup are both valid.
    comparison = (("multi", 1), ("multi", 2))
    return build(documents(), [
        ("Uppercase: north pier 17", direct),
        ("Uppercase: Paper Tides / v2", direct),
        ("When did Larch Jetty open?", Label("fact", ("single", 1), (("Larch Jetty", 0),))),
        ("How many cranes does Pine Jetty have?",
         Label("fact", ("single", 1), (("Pine Jetty", 1),))),
        ("Which opened earlier, Copper Jetty or Pine Jetty?",
         Label("comparison", ("single", 1), (("Copper Jetty", 0), ("Pine Jetty", 0)), comparison)),
        ("Which has more cranes, Larch Jetty or Copper Jetty?",
         Label("comparison", ("single", 1), (("Larch Jetty", 1), ("Copper Jetty", 1)), comparison)),
        ("Where was the designer of Moon Dial born?",
         Label("bridge", ("multi", 2), (("Moon Dial", 0), ("Enid Moss", 0)))),
        ("What did the author of Paper Tides study?",
         Label("bridge", ("multi", 2), (("Paper Tides", 0), ("Rowan Bell", 0)))),
    ])
