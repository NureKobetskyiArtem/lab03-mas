"""Мультиагентна система тріажу баг-репортів на графі ADK 2.x."""

import os

from dotenv import load_dotenv
from google.adk import Workflow
from google.adk.apps import App
from google.adk.models.base_llm import BaseLlm
from google.adk.models.lite_llm import LiteLlm
from google.adk.workflow import JoinNode

from .agents import build_agents
from .nodes import (
    ask_human,
    card_check,
    gate,
    human_decision,
    intake,
    publish,
    reject,
    risk_check,
)

load_dotenv()
MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")


def build_model(temperature: float = 0) -> LiteLlm:
    """Локальна модель в Ollama: ті самі параметри для всіх агентів і базової лінії."""
    return LiteLlm(
        model=f"ollama_chat/{MODEL}",
        temperature=temperature,
        num_ctx=4096,
        think=False,
        num_retries=2,
    )


def build_workflow(model: BaseLlm | str, human: bool = False) -> Workflow:
    a = build_agents(model)
    assessments = JoinNode(name="assessments")  # чекає на обидві паралельні гілки
    edges: list = [
        ("START", intake),
        (intake, {"ok": a["reproducer"], "reject": reject}),
        (a["reproducer"], card_check),
        (
            card_check,
            {"ok": (a["classifier"], a["impact"]), "fix": a["reproducer"], "needs_info": publish},
        ),
        (a["classifier"], assessments),
        (a["impact"], assessments),
        (assessments, a["lead"], gate),
        (
            gate,
            {
                "revise": a["reproducer"],
                "recheck": a["lead"],
                "needs_info": publish,
                "publish": risk_check if human else publish,
            },
        ),
    ]
    if human:
        edges += [
            (risk_check, {"ask": ask_human, "skip": publish}),
            (ask_human, human_decision, publish),
        ]
    # Не більше двох агентів одночасно
    return Workflow(name="triage_team", max_concurrency=2, edges=edges)


root_agent = build_workflow(build_model())
app = App(root_agent=root_agent, name="app")
