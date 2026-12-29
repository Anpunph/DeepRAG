"""Conservative lexical checks for English questions, not a semantic judge."""

import re
import unicodedata

from .contracts import Check, Plan, Step

SLOT = "{bridge}"
_NUMBER = re.compile(r"(?<!\w)[+-]?\d+(?:[.,]\d+)*")
_NEGATION = re.compile(r"\b(?:not|never|no|without|except|neither|nor|excluding)\b|n['’]t\b")
_INJECTION = re.compile(
    r"(?:<\||\|>|</?(?:system|assistant|tool|user)\b|(?:system|assistant|developer)\s*:|"
    r"\b(?:ignore|disregard|override|forget)\b.{0,60}\b"
    r"(?:instructions?|prompt|rules?|previous|above)\b|"
    r"\b(?:api[_ -]?key|system prompt|tool_calls?|function_call)\b|https?://)", re.I
)


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def contains(text: str, part: str) -> bool:
    return bool(re.search(r"(?<!\w)" + re.escape(part) + r"(?!\w)", text))


def safe(text: str) -> bool:
    return (bool(text.strip()) and all(c.isprintable() for c in text)
            and not _INJECTION.search(text) and not re.search(r"[{}]", text))


# Active and passive forms for the directional predicates we can verify locally.
# Unsupported predicates must not inherit a reversible noun template.
_VERBS = {
    "defeat": ("defeated", "defeated"),
    "direct": ("directed", "directed"),
    "found": ("founded", "founded"),
    "write": ("wrote", "written"),
    "publish": ("published", "published"),
    "release": ("released", "released"),
    "produce": ("produced", "produced"),
}


def verb_forms(relation: str) -> tuple[str, str, str] | None:
    word = normalize(relation)
    for base, (past, participle) in _VERBS.items():
        if word in (base, past, participle):
            return base, past, participle
    return None


def bridge_role(text: str, known: str, relation: str) -> str | None:
    """Infer the *missing* role from one unambiguous predicate and known argument."""
    target = re.escape(normalize(known))
    text = normalize(text)
    if _NEGATION.search(text):
        return None
    forms = verb_forms(relation)
    if not forms:
        noun = normalize(relation)
        if noun not in {"author", "writer", "director", "producer", "founder", "president",
                        "capital", "birthplace", "editor", "father", "mother", "parent",
                        "brother", "sister", "spouse", "son", "daughter", "coach", "manager"}:
            return None
        phrase = rf"(?:{noun} of {target}|{target}['’]s {noun})"
        return "nominal" if re.search(rf"(?<!\w){phrase}(?!\w)", text) else None
    return _verb_role(text, target, forms)


def _verb_role(text: str, target: str, forms: tuple[str, str, str]) -> str | None:
    base, past, participle = forms
    if len(re.findall(rf"\b(?:{base}|{past}|{participle})\b", text)) != 1:
        return None
    # "who defeated X" and "X was defeated by whom" ask for the agent.
    agent = rf"(?:{past} {target}|{target} (?:is|was) {participle} by)"
    # "who did X defeat" and "who was defeated by X" ask for the patient.
    patient = rf"(?:{target} (?:{past}|{base})|{participle} by {target})"
    roles = [role for role, pattern in (("agent", agent), ("patient", patient))
             if re.search(rf"(?<!\w){pattern}(?!\w)", text)]
    return roles[0] if len(roles) == 1 else None


def inspect_query(plan: Plan, step: Step, text: str) -> tuple[Check, ...]:
    """Guard explicit conflicts. Retrieval queries need not paraphrase every clue."""
    source = normalize(plan.question)
    plain = text.replace(SLOT, " ")
    actual = normalize(plain)
    checks = [Check("UNSAFE_QUERY", "", any(c.isalnum() for c in plain))]
    if plan.subjects and not step.depends_on:
        subject = normalize(plan.subjects[step.id - 1])
        checks.append(Check("MISSING_SUBJECT", subject, contains(actual, subject)))
        if plan.kind == "comparison":
            other = normalize(plan.subjects[2 - step.id])
            source = re.sub(r"(?<!\w)" + re.escape(other) + r"(?!\w)", " ", source, count=1)
        else:
            expected = bridge_role(source, subject, plan.relation)
            observed = bridge_role(actual, subject, plan.relation)
            if expected and observed:
                checks.append(Check("BRIDGE_ROLE", observed, observed == expected))
    if plan.kind == "simple" and step.id == 2:
        checks.append(Check("DUPLICATE_QUERY", "", actual.rstrip("?.!") != source.rstrip("?.!")))
    numbers = set(_NUMBER.findall(actual))
    original = set(_NUMBER.findall(source))
    # Bridge modifiers can belong to either hop.
    bridge = plan.kind == "bridge"
    checks.append(Check("NUMBER", "", numbers <= original if bridge else numbers == original))
    negative = bool(_NEGATION.search(actual))
    checks.append(Check("NEGATION", "", negative == bool(_NEGATION.search(source))
                        or (bridge and not negative)))
    for left, right in (("before", "after"), ("older", "younger"), ("over", "under")):
        if contains(source, left) != contains(source, right):
            opposite = right if contains(source, left) else left
            if contains(actual, opposite):
                checks.append(Check("REVERSED", opposite, False))
    return tuple(checks)
