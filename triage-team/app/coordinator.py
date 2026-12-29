"""Альтернативна архітектура: координатор сам вирішує, кого з експертів залучити."""

from google.adk import Agent
from google.adk.models.base_llm import BaseLlm

from .agents import LANGUAGE, PRIORITY_SCALE, SEVERITY_SCALE


def build_coordinator(model: BaseLlm | str) -> Agent:
    def expert(name: str, description: str, focus: str) -> Agent:
        return Agent(
            name=name,
            model=model,
            description=description,
            mode="single_turn",
            instruction=f"You are a {focus}. Answer the delegated request briefly and "
            f"concretely, max 8 bullet points. Use only facts from the request. {LANGUAGE}",
        )

    experts = [
        expert(
            "reproduction_expert",
            "Writes steps to reproduce, expected and actual result.",
            "test engineer who writes reproduction steps",
        ),
        expert(
            "severity_expert",
            "Determines component, bug type and severity S1-S5.",
            f"defect classifier. {SEVERITY_SCALE}",
        ),
        expert(
            "impact_expert",
            "Estimates business impact, workaround and priority P1-P3.",
            f"business impact analyst. {PRIORITY_SCALE}",
        ),
    ]
    return Agent(
        name="coordinator",
        model=model,
        instruction=f"""
You coordinate a bug triage team: reproduction_expert, severity_expert, impact_expert.
For the user's request call only the experts whose competence is needed, pass each
of them a focused request with all facts from the report, then merge their answers
into one consistent reply. Do not answer expert questions yourself.
Call each expert at most once.
{LANGUAGE}
""",
        sub_agents=experts,
    )
