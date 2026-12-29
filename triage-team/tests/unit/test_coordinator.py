"""Координатор: делегування, яке обирає модель (тут її замінює сценарій)."""

import asyncio
from collections.abc import AsyncGenerator

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from app.coordinator import build_coordinator
from run_cli import run_once


class CallingLlm(BaseLlm):
    """Координатор викликає severity_expert, експерт відповідає, координатор підсумовує."""

    turn: int = 0

    async def generate_content_async(
        self, llm_request, stream=False
    ) -> AsyncGenerator[LlmResponse, None]:
        if "defect classifier" in str(llm_request.config.system_instruction or ""):
            part = types.Part(text="- S5, помилка в тексті")
        elif self.turn == 0:
            self.turn += 1
            part = types.Part(
                function_call=types.FunctionCall(
                    name="severity_expert", args={"request": "Яка серйозність помилки в тексті?"}
                )
            )
        else:
            part = types.Part(text="Підсумок: S5.")
        yield LlmResponse(content=types.Content(role="model", parts=[part]))


def test_coordinator_delegates_to_one_expert():
    result = asyncio.run(
        run_once(
            build_coordinator(CallingLlm(model="scripted")),
            "Яка серйозність помилки в тексті кнопки?",
        )
    )
    authors = [s["author"] for s in result["trace"]]
    assert "severity_expert" in authors
    assert "reproduction_expert" not in authors and "impact_expert" not in authors
    assert result["trace"][-1]["text"].startswith("Підсумок")


class LoopingLlm(CallingLlm):
    """Координатор щоразу викликає того самого експерта."""

    async def generate_content_async(
        self, llm_request, stream=False
    ) -> AsyncGenerator[LlmResponse, None]:
        self.turn = 0
        async for response in super().generate_content_async(llm_request, stream):
            yield response


def test_endless_delegation_is_stopped_by_call_limit():
    agent = build_coordinator(LoopingLlm(model="scripted"))
    result = asyncio.run(run_once(agent, "Яка серйозність?", max_llm_calls=6))
    assert result["call_limit"] and sum(result["llm_calls"].values()) <= 6
