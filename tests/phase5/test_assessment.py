"""Scripted semantic judgments; verify projection, grounding and local decisions."""
import asyncio
import json
from dataclasses import replace

import httpx
import pytest
from test_planning import BRIDGE, COMPARE, case, envelope, setup

from deeprag.data.contracts import DataError
from deeprag.generation.assessment import assess
from deeprag.generation.offline import QuestionInput, pack
from deeprag.query.tasks import OfflineTasks
from deeprag.retrieval.chunks import windows

LOOKUP = "Where was Iris Vale born?"
ROME = "Iris Vale was born in Rome."
PARIS = "Iris Vale was born in Paris."


def packed(question, *facts, budget=1200):
    hits = [windows(f"Article {i}", (text,))[0] for i, text in enumerate(facts)]
    return pack(QuestionInput("private-id", question), hits, budget=budget)


def check(target, kind, detail, *refs, sides=()):
    return dict(target=target, finding=kind, detail=detail, refs=list(refs), sides=list(sides))


def run(context, *rows, plan=None, reply=None):
    def answer(request):
        assert "authorization" not in request.headers
        body = json.loads(request.content)
        assert body["response_format"]["json_schema"]["name"] == "evidence_v2"
        visible = json.loads(body["messages"][1]["content"])
        targets = {"Q": context.request.question}
        if plan:
            targets.update({str(s.id): s.raw for s in plan.steps})
        assert visible == dict(targets=targets, evidence=context.request.context)
        checks = body["response_format"]["json_schema"]["schema"]["properties"]["checks"]
        assert checks["minItems"] == checks["maxItems"] == len(targets)
        assert checks["items"]["properties"]["target"]["enum"] == list(targets)
        assert checks["items"]["properties"]["refs"]["items"]["enum"] == list(context.request.allowed)
        assert "private-id" not in str(body) and "HIDDEN" not in str(body)
        return reply or envelope(dict(checks=list(rows)))
    return asyncio.run(assess(context, OfflineTasks(httpx.MockTransport(answer)), plan))


def test_single_only_sees_final_packed_evidence():
    context = packed(LOOKUP, ROME, "HIDDEN" * 30, budget=80)
    context.stats["gold"] = "HIDDEN"
    context.mapping["S1"]["private"] = "HIDDEN"
    result = run(context, check("Q", "supported", "Birthplace given", "S1"))
    assert result.status == "sufficient" and not result.gaps
    assert result.receipt.settled and result.receipt.usage.total == 585
    assert result.checks[0].refs == ("S1",)
    assert context.mapping[result.checks[0].refs[0]]["sent_id"] == 0


def test_quote_preserves_corpus_marks_without_relaxing_other_fields():
    quote = "in\u00a0Rome\u200e"
    context = packed(LOOKUP, f"Iris Vale was born {quote}.")
    row = check("Q", "supported", "Birthplace", "S1")
    result = run(context, row)
    assert result.status == "sufficient" and result.checks[0].quotes == (f"Iris Vale was born {quote}.",)
    assert run(context, dict(row, detail=quote)).error == "INVALID_STRING_DETAIL_CHARACTER"
    conflict = packed(LOOKUP, f"Iris Vale was born {quote}.", PARIS)
    for text, error in [(quote, None), ("in Rome", "QUOTE_MISMATCH"), ("\u200e", "INVALID_STRING_SIDES_EMPTY"),
                        ("Rome\u202e", "INVALID_STRING_SIDES_CHARACTER")]:
        disputed = check("Q", "conflict", "Different cities", "S1", "S2", sides=(text, "Paris"))
        assert run(conflict, disputed).error == error


def test_source_mapping_tracks_repeated_hop_headings_and_rejects_duplicate_origins():
    a = windows("Iris", ("Iris Vale is an author.", ROME))[0]
    b = windows("Book", ("A novel.",))[0]
    context = pack(QuestionInput("private-id", LOOKUP), [a, b], leaders=(a.chunk_id, b.chunk_id))
    row = check("Q", "supported", "Birthplace", "S3")
    assert run(context, row).status == "sufficient"
    context.mapping["S3"] = context.mapping["S1"]
    with pytest.raises(DataError, match="UNMAPPED_EVIDENCE"):
        run(context, row)


def test_unmapped_sources_never_dispatch():
    tasks = OfflineTasks(httpx.MockTransport(lambda _: pytest.fail("unexpected dispatch")))
    context = packed(LOOKUP, ROME)
    source = context.mapping["S1"]
    for bad in ({}, dict(source, title="Elsewhere"), dict(source, sent_id=False),
                dict(source, chunk_id="f" * 64)):
        with pytest.raises(DataError, match="UNMAPPED_EVIDENCE"):
            asyncio.run(assess(replace(context, mapping={"S1": bad}), tasks))


def test_swapped_sentence_origins_and_stale_text_never_dispatch():
    tasks = OfflineTasks(httpx.MockTransport(lambda _: pytest.fail("unexpected dispatch")))
    context = pack(QuestionInput("private-id", LOOKUP), list(windows("Iris", (ROME, PARIS))))
    swapped = {"S1": context.mapping["S2"], "S2": context.mapping["S1"]}
    changed = replace(context.request, context=context.request.context.replace("Rome", "Milan"))
    for bad in (replace(context, mapping=swapped), replace(context, request=changed)):
        with pytest.raises(DataError, match="UNMAPPED_EVIDENCE"):
            asyncio.run(assess(bad, tasks))


def test_bridge_alternative_chain_and_disconnected_names():
    plan = setup(BRIDGE, case())[1].plan
    assert plan.valid
    alias = "Glass Harbor was written by Dawn, the pen name of Iris Vale."
    link, city = "S1", "S2"
    first = check("1", "supported", "Author identified", link)
    second = check("2", "supported", "Birthplace given", city)
    ok = run(packed(BRIDGE, alias, ROME), check("Q", "supported", "Alias links both", link, city),
             first, second, plan=plan)
    assert ok.status == "sufficient" and ok.checks[0].refs == ("S1", "S2")
    wrong = "Another Iris Vale was born in Rome."
    gap = run(packed(BRIDGE, alias, wrong), check("Q", "chain", "Namesakes not linked", link, city),
              first, second, plan=plan)
    assert gap.status == "insufficient" and [g.kind for g in gap.gaps] == ["chain"]


def test_direct_evidence_answers_question_without_naming_planned_bridge():
    plan = setup(BRIDGE, case())[1].plan
    fact = "The author of Glass Harbor was born in Rome."
    result = run(packed(BRIDGE, fact),
                 check("Q", "supported", "Birthplace given for the author", "S1"),
                 check("1", "entity", "Author not named"),
                 check("2", "chain", "Cannot bind the name"), plan=plan)
    assert result.status == "sufficient" and not result.gaps
    assert [c.kind for c in result.checks] == ["supported", "entity", "chain"]


def test_target_order_is_irrelevant_but_identity_and_grounding_are_required():
    plan = setup(BRIDGE, case())[1].plan
    context = packed(BRIDGE, "The author of Glass Harbor was born in Rome.")
    q = check("Q", "supported", "Direct", "S1")
    a, b = check("1", "entity", "Unknown author"), check("2", "chain", "Missing link")
    result = run(context, a, b, q, plan=plan)
    assert result.status == "sufficient"
    assert [(c.target, c.question) for c in result.checks] == [
        ("Q", BRIDGE), ("1", plan.steps[0].raw), ("2", plan.steps[1].raw)]
    for rows in ((q, q, q), (q, q, a), (a, b, dict(q, target="3"))):
        assert run(context, *rows, plan=plan).error == "CHECK_TARGET_MISMATCH"
    assert run(context, a, plan=plan).error == "ARRAY_SHAPE"
    for missing in ("Q", "1", "2"):
        rows = [dict(q, target=t, refs=[] if t == missing else ["S1"]) for t in ("1", "2", "Q")]
        assert run(context, *rows, plan=plan).error == "MISSING_SUPPORT"


@pytest.mark.parametrize("kind", ["entity", "relation"])
def test_missing_bridge_target(kind):
    plan = setup(BRIDGE, case())[1].plan
    result = run(packed(BRIDGE, "Glass Harbor is a novel."),
                 check("Q", "chain", "Author unknown"),
                 check("1", kind, "Identify the author of Glass Harbor"),
                 check("2", "attribute", "Birthplace unknown"), plan=plan)
    assert result.status == "insufficient"
    assert result.gaps[1].kind == kind and result.gaps[1].question == plan.steps[0].raw


def test_comparison_requires_matching_dates_and_both_sides():
    plan = setup(COMPARE, case("comparison"))[1].plan
    assert plan.valid
    left = "Mount Ember was 500 meters high in 1990."
    right = "Mount Jade was 600 meters high in 1991."
    a, b = "S1", "S2"
    first = check("1", "supported", "Ember measured", a)
    gap = run(packed(COMPARE, left, right), check("Q", "attribute", "No same-year pair", a, b),
              first, check("2", "attribute", "Need Jade height in 1990", b), plan=plan)
    assert gap.status == "insufficient" and gap.gaps[-1].target == "2"
    both = run(packed(COMPARE, left, right.replace("1991", "1990")),
               check("Q", "supported", "Comparable measurements", a, b),
               first, check("2", "supported", "Jade measured", b), plan=plan)
    assert both.status == "sufficient"


def test_rejected_rewrite_does_not_hide_valid_raw_steps_or_bypass_unsettled_plan():
    proposal = case()
    proposal["first"]["rewrite"] = "HIDDEN unrelated query"
    plan = setup(BRIDGE, proposal)[1].plan
    assert not plan.valid
    context = packed(BRIDGE, "Glass Harbor is a novel.")
    result = run(context, *(check(t, "chain", "Missing author") for t in ("Q", "1", "2")), plan=plan)
    assert result.status == "insufficient" and len(result.gaps) == 3
    unsettled = replace(plan, receipt=replace(plan.receipt, usage=None, fault="TRANSPORT_FAILURE"))
    with pytest.raises(DataError, match="UNSETTLED"):
        run(context, plan=unsettled)


def test_conflict_requires_two_distinct_grounded_sides():
    row = check("Q", "conflict", "Incompatible birthplaces for Iris Vale", "S1", "S2", sides=("Rome", "Paris"))
    result = run(packed(LOOKUP, ROME, PARIS), row)
    assert result.status == "conflict" and result.gaps[0].quotes == ("Rome", "Paris")
    duplicate = check("Q", "conflict", "Two claims", "S1", "S2", sides=("Rome", "in Rome"))
    assert run(packed(LOOKUP, ROME, ROME), duplicate).error == "MISSING_CONFLICT_SIDES"


def test_conflict_preserves_unit_case_but_ignores_formatting():
    question = "What is the rated power?"
    low, high = "Rated power is 10 mW.", "Rated power is 10 MW."
    row = check("Q", "conflict", "Different ratings", "S1", "S2", sides=("10 mW", "10 MW"))
    assert run(packed(question, low, high), row).status == "conflict"
    formatted = "10\u00a0mW\u200e"
    same_line = dict(row, sides=[low, formatted])
    duplicate = packed(question, low, f"Rated power is {formatted}.")
    assert run(duplicate, same_line).error == "MISSING_CONFLICT_SIDES"
    same_quote = dict(row, sides=["10 mW", formatted])
    other = packed(question, low, f"Rating: {formatted}.")
    assert run(other, same_quote).error == "MISSING_CONFLICT_SIDES"


@pytest.mark.parametrize("row,code", [
    (check("Q", "supported", "No citation"), "MISSING_SUPPORT"),
    (check("Q", "supported", "Not visible", "S2"), "INVALID_REFERENCE"),
    (check("Q", "supported", "Wrong format", "[S1]"), "INVALID_REFERENCE"),
    (check("Q", "supported", "Invented", "S1", sides=["Paris"]), "QUOTE_MISMATCH"),
    (check("Q", "conflict", "One side", "S1", sides=["Rome"]), "MISSING_CONFLICT_SIDES"),
    (check("1", "supported", "Wrong step", "S1"), "CHECK_TARGET_MISMATCH"),
    ({"answer": "Rome"}, "OBJECT_FIELDS"),
])
def test_invalid_judgment_is_a_technical_error(row, code):
    result = run(packed(LOOKUP, ROME), row)
    assert result.status == "error" and result.error == code and result.receipt.settled
    assert not result.checks and not result.gaps


def test_no_dispatch_on_empty_oversize_or_mismatched_inputs():
    tasks = OfflineTasks(httpx.MockTransport(lambda _: pytest.fail("unexpected dispatch")))
    empty = asyncio.run(assess(packed(LOOKUP), tasks))
    assert empty.status == "insufficient" and empty.receipt is None
    large = asyncio.run(assess(packed(LOOKUP, "界" * 1100), tasks))
    assert large.status == "error" and large.error == "INPUT_BUDGET"
    assert not large.receipt.settled
    context = packed(LOOKUP, ROME)
    with pytest.raises(DataError, match="VISIBLE_ID_MISMATCH"):
        asyncio.run(assess(replace(context, mapping={}), tasks))
    with pytest.raises(DataError, match="PLAN_QUESTION_MISMATCH"):
        asyncio.run(assess(context, tasks, setup(BRIDGE, case())[1].plan))


def test_incomplete_output_never_becomes_a_gap():
    result = run(packed(LOOKUP, ROME), reply=envelope({}, finish="length"))
    assert result.error == "INCOMPLETE_OUTPUT" and result.receipt.settled and not result.gaps
