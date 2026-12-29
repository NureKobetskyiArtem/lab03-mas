"""Експеримент: команда агентів проти одного агента на тих самих зверненнях.

uv run python -m eval.run_experiment   -> eval/results.csv, eval/runs.json, eval/blind.md
"""

import asyncio
import csv
import json
import random
import re
from pathlib import Path

from app.nodes import card_issues, render_report, triage_issues
from run_cli import run_once, solo_state

HERE = Path(__file__).parent


def metrics(item: dict, state: dict, result: dict) -> dict:
    """Детерміновані ознаки якості результату і вартість."""
    bug, triage = state.get("bug") or {}, state.get("triage") or {}
    asked = state.get("stop_reason") == "needs_info"
    vague = item["severity"] is None
    return {
        "steps": len(bug.get("steps", [])),
        "card_issues": 0 if asked else len(card_issues(bug, item["request"])),
        "triage_issues": 0 if asked else len(triage_issues(triage)),
        "severity": "-" if asked else triage.get("severity"),
        "severity_ok": asked if vague else not asked and triage.get("severity") == item["severity"],
        "priority": "-" if asked else triage.get("priority"),
        "priority_ok": asked if vague else not asked and triage.get("priority") == item["priority"],
        "drafts": state.get("drafts", 1),
        "stop_reason": state.get("stop_reason"),
        "llm_calls": sum(result["llm_calls"].values()),
        "tokens": sum(result["tokens"].values()),
        "seconds": result["seconds"],
    }


def blind_report(report: str) -> str:
    """Прибирає розділ «Рішення», за яким видно систему."""
    return re.split(r"\n## Рішення", report)[0].strip()


async def experiment(team, solo, requests: list[dict]) -> tuple[list[dict], list[dict]]:
    rows, runs = [], []
    for item in requests:
        for system, agent in (("team", team), ("solo", solo)):
            result = await run_once(agent, item["request"], live=True)
            state = result["state"] if system == "team" else solo_state(result["state"])
            rows.append({"id": item["id"], "system": system, **metrics(item, state, result)})
            runs.append(
                {
                    "id": item["id"],
                    "system": system,
                    "report": render_report(state),
                    "result": result,
                }
            )
            print(rows[-1], flush=True)
    return rows, runs


def main() -> None:
    from app.agent import build_model, build_workflow
    from app.baseline import build_solo_agent

    model = build_model()
    requests = json.loads((HERE / "requests.json").read_text(encoding="utf-8"))
    rows, runs = asyncio.run(experiment(build_workflow(model), build_solo_agent(model), requests))
    with open(HERE / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (HERE / "runs.json").write_text(
        json.dumps(runs, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    # Для сліпої оцінки: звіти перемішано, ключ лежить в окремому файлі
    order = random.sample(range(len(runs)), len(runs))
    (HERE / "blind.md").write_text(
        "\n\n".join(
            f"<!-- звіт {n} -->\n\n**Звіт {n}, звернення {runs[i]['id']}**\n\n{blind_report(runs[i]['report'])}"
            for n, i in enumerate(order, 1)
        ),
        encoding="utf-8",
    )
    key = {n: [runs[i]["id"], runs[i]["system"]] for n, i in enumerate(order, 1)}
    (HERE / "blind_key.json").write_text(json.dumps(key), encoding="utf-8")


if __name__ == "__main__":
    main()
