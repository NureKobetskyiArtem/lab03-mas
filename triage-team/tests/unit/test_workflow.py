"""Тести оркестрації графа на підмінній моделі."""

import asyncio

from app.agent import build_workflow
from app.nodes import MAX_DRAFTS, MAX_LEAD_FIXES
from run_cli import run_once
from tests.fixtures import (
    APPROVE,
    CARD,
    CLASSIFIER,
    IMPACT_ANALYST,
    LEAD,
    REPRODUCER,
    REQUEST,
    REVISE,
    script,
)
from tests.scripted import ScriptedLlm


def run(replies, request=REQUEST, human=None):
    model = ScriptedLlm(model="scripted", script=replies)
    graph = build_workflow(model, human=human is not None)
    result = asyncio.run(run_once(graph, request, lambda _: human))
    return result, model


def routes(result):
    return [s["route"] for s in result["trace"] if s["route"]]


def test_approved_on_first_round():
    result, model = run(script())
    state = result["state"]
    assert state["stop_reason"] == "approved" and state["drafts"] == 1
    assert "**Severity:** S2" in state["report"] and "1. Відкрити бронювання 12" in state["report"]
    assert sorted(model.calls) == sorted([REPRODUCER, CLASSIFIER, IMPACT_ANALYST, LEAD])
    assert routes(result) == ["ok", "ok", "publish"]


def test_join_waits_for_both_branches():
    result, model = run(script())
    assert model.calls[0] == REPRODUCER and model.calls[-1] == LEAD
    names = [s["node"].split("@")[0] for s in result["trace"]]
    assert names.index("assessments") > max(
        names.index("classifier"), names.index("impact_analyst")
    )


def test_lead_sees_results_of_all_agents():
    _, model = run(script())
    lead = model.instructions[-1]
    assert "Створено два платежі" in lead and "payment" in lead and "Гості, які платять" in lead


def test_revise_loop_then_approve():
    result, model = run(script(card=[CARD, CARD], lead=[REVISE, APPROVE]))
    assert result["state"]["drafts"] == 2
    assert model.calls.count(REPRODUCER) == 2
    second = [i for i in model.instructions if REPRODUCER in i][1]
    assert "Додай суму платежу" in second


def test_loop_is_bounded():
    result, model = run(script(lead=[REVISE]))
    assert result["state"]["stop_reason"] == "max_drafts"
    assert model.calls.count(LEAD) == MAX_DRAFTS
    assert "Невиконані зауваження" in result["state"]["report"]


def test_bad_card_goes_back_without_other_agents():
    bad = {**CARD, "steps": ["Оплатити"]}
    result, model = run(script(card=[bad, CARD]))
    assert model.calls[:2] == [REPRODUCER, REPRODUCER]
    assert model.calls.count(CLASSIFIER) == 1 and result["state"]["stop_reason"] == "approved"


def test_invalid_severity_returns_to_lead_only():
    wrong = {**APPROVE, "severity": "Critical"}
    result, model = run(script(lead=[wrong, APPROVE]))
    assert routes(result) == ["ok", "ok", "recheck", "publish"]
    assert model.calls.count(LEAD) == 2 and model.calls.count(REPRODUCER) == 1
    assert "severity має бути одним із" in model.instructions[-1]


def test_recheck_is_bounded():
    result, model = run(script(lead=[{**APPROVE, "severity": "Critical"}]))
    assert model.calls.count(LEAD) == MAX_LEAD_FIXES + 1
    assert result["state"]["stop_reason"] == "invalid_triage"
    assert "Порушення, які не вдалося виправити" in result["state"]["report"]


def test_vague_report_gets_questions_after_one_call():
    vague = {**CARD, "steps": [], "missing_info": ["Яку сторінку ви відкрили?"]}
    result, model = run(script(card=[vague]))
    assert model.calls == [REPRODUCER]
    assert result["state"]["stop_reason"] == "needs_info"
    assert "Яку сторінку ви відкрили?" in result["state"]["report"]


def test_short_request_is_rejected_without_llm():
    result, model = run({}, request="не працює")
    assert model.calls == []
    assert any("Звернення відхилено" in s["text"] for s in result["trace"])


def test_personal_data_does_not_reach_model():
    _, model = run(script(), request=REQUEST + " Пишіть на guest@example.com, +38 050 123 45 67.")
    assert all("guest@example.com" not in i and "123 45" not in i for i in model.instructions)


def test_human_changes_severity():
    result, model = run(script(), human="S3 P2")
    assert result["state"]["triage"]["severity"] == "S3"
    assert "змінено на S3 P2" in result["state"]["report"]
    assert (
        model.calls.count(LEAD) == 1
    )  # після відповіді людини граф продовжується, а не починається


def test_human_is_not_asked_for_minor_defect():
    minor = {**APPROVE, "severity": "S4", "priority": "P3"}
    result, _ = run(script(lead=[minor]), human="S1 P1")
    assert "skip" in routes(result) and "human" not in result["state"]


def test_question_to_reporter_stops_the_loop():
    ask = {**APPROVE, "decision": "ASK_REPORTER", "comments": ["Що саме ви натиснули?"]}
    result, model = run(script(lead=[ask]))
    assert result["state"]["stop_reason"] == "needs_info" and len(model.calls) == 4
    assert model.calls.count(REPRODUCER) == 1
    assert "Що саме ви натиснули?" in result["state"]["report"]
