"""Модульні тести детермінованих функцій."""

import pytest

from app.nodes import card_issues, mask_personal_data, render_report, triage_issues
from tests.fixtures import APPROVE, CARD, REQUEST


def test_good_card_has_no_issues():
    assert card_issues(CARD, REQUEST) == []


@pytest.mark.parametrize(
    ("change", "text"),
    [
        ({"steps": ["Один крок"]}, "2-8 кроків"),
        ({"steps": ["а"] * 9}, "2-8 кроків"),
        ({"expected": " "}, "Порожнє поле expected"),
        ({"expected": CARD["actual"]}, "збігаються"),
        ({"steps": ["Відкрити /payments", "Сплатити 500"]}, "немає у зверненні: /payments, 500"),
    ],
)
def test_card_issues(change, text):
    assert any(text in issue for issue in card_issues({**CARD, **change}, REQUEST))


@pytest.mark.parametrize(
    ("severity", "priority", "count"),
    [
        ("S2", "P1", 0),
        ("S5", "P3", 0),
        ("Critical", "P1", 1),
        ("S2", "High", 1),
        ("S1", "P3", 1),
        ("S5", "P1", 1),
        (None, None, 2),
    ],
)
def test_triage_issues(severity, priority, count):
    assert len(triage_issues({"severity": severity, "priority": priority})) == count


def test_mask_keeps_other_numbers():
    text = mask_personal_data("Бронювання 12, 10.01.2027, a.b@nure.ua, 0501234567")
    assert text == "Бронювання 12, 10.01.2027, [пошта], [телефон]"


def test_report_survives_empty_state():
    assert "Severity:** ?" in render_report({})
    assert "S2" in render_report({"bug": CARD, "triage": APPROVE})
