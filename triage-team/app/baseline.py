"""Базова лінія: один агент виконує роботу всієї команди за один виклик."""

from google.adk import Agent
from google.adk.models.base_llm import BaseLlm
from pydantic import BaseModel

from .agents import LANGUAGE, PRIORITY_SCALE, SEVERITY_SCALE
from .schemas import BugCard, Classification, Impact, TriageDecision


class SoloResult(BaseModel):
    bug: BugCard
    classification: Classification
    impact: Impact
    triage: TriageDecision


def build_solo_agent(model: BaseLlm | str) -> Agent:
    return Agent(
        name="solo",
        model=model,
        instruction=f"""
You are a whole triage team of a hotel booking system in one person. For the bug report:
1) write ONE bug card with 2-8 steps, expected and actual result. Use only facts
   from the report, do not invent addresses, numbers, browsers or names. If the
   report does not say what the user did, return an empty steps list and write
   1-4 questions in missing_info;
2) choose the component, the bug type and the severity;
3) describe who is affected, the risk for money and data, a workaround, the priority;
4) make the final decision with severity, priority and a reason: APPROVE if a developer
   can start working, ASK_REPORTER if nobody can reproduce the bug from this report.
{SEVERITY_SCALE}
{PRIORITY_SCALE}
{LANGUAGE}
""",
        output_schema=SoloResult,
        output_key="solo",
    )
