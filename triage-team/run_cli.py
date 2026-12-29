"""Запуск системи з термінала зі збереженням звіту і трасування.

uv run python run_cli.py "текст звернення" [--mode team|solo|coordinator] [--human]
"""

import argparse
import asyncio
import json
import time
from collections import defaultdict
from pathlib import Path

from google.adk import Workflow
from google.adk.agents.invocation_context import LlmCallsLimitExceededError
from google.adk.agents.run_config import RunConfig
from google.adk.runners import InMemoryRunner
from google.genai import types

APP_NAME = "triage_team"
HUMAN_CALL = "adk_request_input"


async def run_once(
    agent, request: str, answer_human=None, live: bool = False, max_llm_calls: int = 40
) -> dict:
    """Виконує агента або граф один раз і повертає стан, трасування і метрики.

    live друкує події під час роботи. max_llm_calls зупиняє запуск, який зациклився.
    answer_human(message) викликається, коли граф чекає на відповідь людини.
    """
    runner = InMemoryRunner(agent=agent, app_name=APP_NAME)
    session = await runner.session_service.create_session(app_name=APP_NAME, user_id="student")
    trace, calls, tokens = [], defaultdict(int), defaultdict(int)
    started = time.perf_counter()
    message = types.Content(role="user", parts=[types.Part(text=request)])
    stopped = False
    while message:
        pending = None
        try:
            async for event in runner.run_async(
                user_id="student",
                session_id=session.id,
                new_message=message,
                run_config=RunConfig(max_llm_calls=max_llm_calls),
            ):
                parts = (event.content.parts or []) if event.content else []
                text = "".join(p.text or "" for p in parts)
                for part in parts:
                    call = part.function_call
                    if call and call.name == HUMAN_CALL:
                        pending = call
                        text = f"[людина] {(call.args or {}).get('message', '')}"
                    elif call:
                        text += f"[виклик] {call.name}({json.dumps(call.args, ensure_ascii=False)})"
                route = event.actions.route if event.actions else None
                # Події вузлів-функцій мають автором сам граф; їх не рахуємо як виклики LLM
                from_model = (
                    text
                    and event.author != "user"
                    and not (isinstance(agent, Workflow) and event.author == agent.name)
                )
                if event.usage_metadata or from_model:
                    calls[event.author] += 1
                if event.usage_metadata:
                    tokens[event.author] += event.usage_metadata.total_token_count or 0
                node = (event.node_info.path or "") if event.node_info else ""
                trace.append(
                    {
                        "t": round(time.perf_counter() - started, 2),
                        "author": event.author,
                        "node": node.split("/")[-1],
                        "route": route,
                        "text": text[:1500],
                    }
                )
                if live:
                    print_step(trace[-1])
        except LlmCallsLimitExceededError:
            stopped = True
        message = None
        if pending:
            reply = answer_human((pending.args or {}).get("message", "")) if answer_human else "так"
            trace.append(
                {
                    "t": round(time.perf_counter() - started, 2),
                    "author": "user",
                    "node": "",
                    "route": None,
                    "text": reply,
                }
            )
            message = types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=pending.id, name=pending.name, response={"result": reply}
                        )
                    )
                ],
            )
    session = await runner.session_service.get_session(
        app_name=APP_NAME, user_id="student", session_id=session.id
    )
    return {
        "state": dict(session.state) if session else {},
        "trace": trace,
        "llm_calls": dict(calls),
        "tokens": dict(tokens),
        "seconds": round(time.perf_counter() - started, 2),
        "call_limit": stopped,
    }


def solo_state(state: dict) -> dict:
    """Приводить відповідь одного агента до того самого вигляду, що й стан графа."""
    solo = state.get("solo") or {}
    bug = solo.get("bug") or {}
    asks = (not bug.get("steps") and bug.get("missing_info")) or (
        (solo.get("triage") or {}).get("decision") == "ASK_REPORTER"
    )
    return {**solo, "drafts": 1, "stop_reason": "needs_info" if asks else "single call"}


def print_step(step: dict) -> None:
    line = f"{step['t']:>7}s  {step['author']:<15} {step['node']:<18} {step['route'] or '-'}"
    print(line, flush=True)


def main() -> None:
    from app.agent import build_model, build_workflow
    from app.baseline import build_solo_agent
    from app.coordinator import build_coordinator
    from app.nodes import render_report

    parser = argparse.ArgumentParser()
    parser.add_argument("request")
    parser.add_argument("--mode", choices=["team", "solo", "coordinator"], default="team")
    parser.add_argument("--human", action="store_true", help="підтверджувати S1 і S2 вручну")
    args = parser.parse_args()
    model = build_model()
    if args.mode == "team":
        agent = build_workflow(model, human=args.human)
    else:
        agent = {"solo": build_solo_agent, "coordinator": build_coordinator}[args.mode](model)
    result = asyncio.run(
        run_once(agent, args.request, lambda text: input(f"\n{text}\n> "), live=True)
    )
    state = result["state"]
    if args.mode == "coordinator":
        report = result["trace"][-1]["text"]
    else:
        report = state.get("report") or render_report(
            solo_state(state) if args.mode == "solo" else state
        )
    print(f"\n{report}")
    print(
        f"\n[{args.mode}] LLM calls: {result['llm_calls']}, "
        f"tokens: {sum(result['tokens'].values())}, time: {result['seconds']} s"
    )
    out = Path("runs") / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.mode}_report.md").write_text(report, encoding="utf-8")
    (out / f"{args.mode}_trace.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
