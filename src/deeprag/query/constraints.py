"""Conservative lexical checks for English questions, not a semantic judge."""

import re
import unicodedata

from deeprag.data.contracts import DataError

from .contracts import Anchor, Check, Plan, Step

SLOT = "{bridge}"
TYPES = ("entity", "relation", "attribute", "time", "number", "unit", "negation",
         "direction", "range", "answer_type")

# Keep signs, unit boundaries and polarity. Do not normalize evidence for substitution.
_RULES = {
    "relation": (r"\b(?:author|writer|director|producer|founder|president|capital|"
                 r"birthplace|born|wrote|directed|founded|published|released|"
                 r"exceed|located|married|won|defeat|defeated)\b"),
    "number": r"(?<![\w.])[+-]?\d+(?:[.,]\d+)*(?:st|nd|rd|th)?(?!\d)",
    "unit": (r"(?<![^\W\d_])(?:km/h|km|kg|cm|mm|mph|m|ft|lb|lbs|miles?|meters?|"
             r"kilometers?|kilometres?|metres?|grams?|years?|months?|days?|hours?|"
             r"minutes?|seconds?|dollars?|usd|million|billion|percent)\b|[%$€£]"),
    "time": r"\b(?:before|after|during|since|until|prior to|later than|earlier than)\b",
    "negation": r"\b(?:not|never|no|without|except|neither|nor|excluding)\b|n['’]t\b",
    "range": (r"\b(?:at least|at most|between|within|only|outside|over|under|"
              r"more than|less than|from|through)\b|[<>]=?|[≤≥]"),
    "direction": (r"\b(?:older|younger|oldest|youngest|earlier|later|earliest|latest|"
                  r"first|last|taller|shorter|tallest|shortest|larger|smaller|largest|"
                  r"smallest|higher|lower|highest|lowest|longer|longest|faster|slower|"
                  r"greater|fewer|more|less|most|least|newer|newest|closer|farther)\b"),
}
_PAIRS = re.compile(
    rf"(?:{_RULES['time']}|{_RULES['range']})\s*{_RULES['number']}"
    rf"|{_RULES['number']}\s*(?:{_RULES['unit']})", re.I
)
_NAME = re.compile(
    r"\b[A-ZÀ-ÖØ-Þ][\w’'.-]*(?:[ \t]+(?:(?:of|the|and|de|van) )?[A-ZÀ-ÖØ-Þ][\w’'.-]*)*"
)
_LEADING = frozenset((
    "who whom whose where when what which how why is was are were did do does has had "
    "have can could name find give list identify the a an in on at for from between "
    "compare both before after during since not without"
).split())
_ANSWER = re.compile(
    r"^(?:who|where|when|how many|how much|(?:which|what) (?:city|country|year|"
    r"person|state|date|language|nationality|name|university|team|film|book|river))\b", re.I
)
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


def _names(text: str) -> list[str]:
    names = []
    # Split coordinated subjects even when both begin with a capital.
    for m in _NAME.finditer(text):
        for phrase in m.group().split(" and "):
            words = phrase.rstrip(".'").removesuffix("'s").split()
            while words and words[0].casefold() in _LEADING:
                words.pop(0)
            if words:
                names.append(" ".join(words))
    return names


def extract(text: str) -> tuple[tuple[str, str], ...]:
    """Recognizable signals only. Unrecognized relations still need review."""
    pairs = [("entity", n) for n in _names(text)]
    pairs.extend(("entity", n) for n in re.findall(r'"([^"]+)"', text))
    for kind, pattern in _RULES.items():
        for match in re.finditer(pattern, text, re.I):
            pairs.append((kind, match.group()))
    if m := _ANSWER.match(text):
        pairs.append(("answer_type", m.group()))
    return tuple(dict.fromkeys(pairs))


def _anchored(signal: str, anchors: tuple[Anchor, ...]) -> bool:
    return any(contains(normalize(a.text), normalize(signal)) for a in anchors)


# Only normalize explicit equivalents. Keep modifiers (e.g. population density),
# dates, units and direction, even if the proposed anchor list omitted them.
_PROPERTY_ALIASES = {
    r"(?:number|count) of (?:residents|inhabitants|people)|population size": "population",
    r"residents|inhabitants": "population",
    r"surface area": "area",
    r"elevation|altitude": "height",
}
_QUESTION_WORDS = frozenset((
    "a an the which what who whose how of or and in on at by for to as with "
    "is are was were has have had do does did between both two than compare"
).split())


def _property_text(text: str) -> str:
    for pattern, canonical in _PROPERTY_ALIASES.items():
        text = re.sub(rf"\b(?:{pattern})\b", canonical, text)
    return text


def _comparison_terms(text: str, objects: tuple[str, ...]) -> set[str]:
    """Compare substantive words outside object spans, not model-selected labels."""
    for name in sorted(objects, key=len, reverse=True):
        text = re.sub(r"(?<!\w)" + re.escape(name) + r"(?!\w)(?:['’]s)?", " ", text)
    terms = set(re.findall(r"\w+", _property_text(text))) - _QUESTION_WORDS
    # Allow spelling out the dimension implicit in a vertical comparison.
    if terms & {"taller", "tallest"} or (
            terms & {"mountain", "mountains"} and terms & {"higher", "lower", "highest", "lowest"}):
        terms.add("height")
    return terms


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
    if re.search(_RULES["negation"], text):
        return None
    forms = verb_forms(relation)
    if not forms:
        noun = normalize(relation)
        if noun not in {"author", "writer", "director", "producer", "founder", "president",
                        "capital", "birthplace", "editor"}:
            return None
        phrase = rf"(?:{noun} of {target}|{target}['’]s {noun})"
        return "nominal" if re.search(rf"(?<!\w){phrase}(?!\w)", text) else None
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


def allocation(question: str, kind: str, anchors: tuple[Anchor, ...],
               assignments: tuple[tuple[Anchor, ...], ...]) -> tuple[Check, ...]:
    """Check the source independently, including omissions from the proposed plan."""
    checks = []
    expected = extract(question)
    for category, value in expected:
        eligible = anchors
        if category == "entity":
            eligible = tuple(a for a in anchors if a.type == "entity")
        if category == "relation":
            eligible = tuple(a for a in anchors if a.type in ("relation", "attribute", "entity"))
        checks.append(Check("SOURCE_" + category.upper(), value, _anchored(value, eligible)))
    if kind == "comparison":
        objects = sorted((a for a in anchors if a.type == "entity"),
                         key=lambda a: question.index(a.text))
        if len(objects) != 2:
            raise DataError("COMPARISON_OBJECTS")
        # Do not let an oversized entity span hide a property from both checks.
        names = {normalize(value) for category, value in expected if category == "entity"}
        if len(names) == 2 and names != {normalize(a.text) for a in objects}:
            raise DataError("COMPARISON_OBJECTS")
        for i, step in enumerate(assignments):
            checks.append(Check("OBJECT_ORDER", objects[i].text,
                                objects[i] in step and objects[1 - i] not in step))
            checks.append(Check("SHARED_ATTRIBUTE", "",
                                all(a in step for a in anchors if a.type != "entity")))
    elif kind == "simple":
        checks.append(Check("SIMPLE_TARGET", "", all(set(s) == set(anchors)
                                                    for s in assignments)))
    elif kind == "bridge":
        for i, step in enumerate(assignments):
            relations = [a for a in step if a.type == "relation"]
            if not relations or (i == 0 and len(relations) != 1):
                raise DataError("BRIDGE_RELATION")
        checks.append(Check("BRIDGE_SUBJECT", "", any(a.type == "entity" for a in assignments[0])))
        for category, value in expected:
            if category == "answer_type":
                checks.append(Check("TARGET_TYPE", value, _anchored(value, assignments[1])))
    return tuple(checks)


def inspect_query(plan: Plan, step: Step, text: str,
                  entity: str | None = None) -> tuple[Check, ...]:
    """Check each template and recheck the actual text, with provenance for a filled slot."""
    anchors = plan.anchors if plan.kind == "simple" else plan.assigned(step)
    plain = text.replace(SLOT, "") if entity is None else text
    checks = [Check("UNSAFE_QUERY", "", len(text) <= 512 and safe(plain))]
    if entity is not None:
        checks.append(Check("FILL_BOUNDARY", entity, contains(text, entity)))
    norm = normalize(plain)
    for anchor in anchors:
        required, actual = normalize(anchor.text), norm
        if plan.kind == "comparison" and anchor.type in ("attribute", "relation"):
            required, actual = _property_text(required), _property_text(actual)
        checks.append(Check("MISSING_" + anchor.type.upper(), anchor.text,
                            contains(actual, required)))
    for match in _PAIRS.finditer(plan.question):
        phrase = match.group()
        if any(_anchored(m.group(), anchors) for m in re.finditer(_RULES["number"], phrase)):
            checks.append(Check("QUALIFIED_NUMBER", phrase, contains(norm, normalize(phrase))))
    if plan.kind == "comparison":
        objects = tuple(normalize(a.text) for a in plan.anchors if a.type == "entity")
        expected = _comparison_terms(normalize(plan.question), objects)
        actual = _comparison_terms(norm, objects)
        checks.append(Check("COMPARISON_ATTRIBUTE", " ".join(sorted(expected)),
                            bool(expected) and actual == expected))
        for a in plan.anchors:
            if a.type == "entity" and a not in anchors:
                checks.append(Check("OTHER_OBJECT", a.text, not contains(norm, normalize(a.text))))
    if plan.kind == "bridge" and step.id == 1:
        known = [a.text for a in anchors if a.type == "entity"]
        relation = next(a.text for a in anchors if a.type == "relation")
        role = bridge_role(plan.question, known[0], relation) if len(known) == 1 else None
        checks.append(Check("BRIDGE_ROLE", role or "unknown",
                            role is not None and bridge_role(text, known[0], relation) == role))

    # A slot value can itself contain numbers or names. Only the exact inserted
    # span is exempt, never unrelated additions elsewhere in the rewrite.
    source = normalize(plan.question)
    original = {(kind, normalize(s)) for kind, s in extract(plan.question)}
    for kind, value in extract(plain):
        token = normalize(value)
        if kind == "answer_type" and plan.kind == "bridge" and step.id == 1:
            continue  # The first subquestion can ask for a different type.
        allowed = ((kind, token) in original if kind != "entity" else contains(source, token))
        if entity and contains(normalize(entity), token):
            allowed = True
        checks.append(Check("ADDED_" + kind.upper(), value, allowed))
    return tuple(checks)
