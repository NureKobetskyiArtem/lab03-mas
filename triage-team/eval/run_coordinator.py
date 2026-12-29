"""Координатор: три запити по три повтори. uv run python -m eval.run_coordinator

Temperature 0,7: за нульової повтори однакові й нічого не кажуть про стабільність.
"""

import asyncio
import json
from pathlib import Path

from app.agent import build_model
from app.coordinator import build_coordinator
from run_cli import run_once

HERE = Path(__file__).parent
REPEATS = 3
MAX_LLM_CALLS = 10  # без межі координатор викликав тих самих експертів знову і знову
EXPERTS = ("reproduction_expert", "severity_expert", "impact_expert")


async def experiment(agent, requests: list[dict]) -> list[dict]:
    rows = []
    for item in requests:
        for repeat in range(1, REPEATS + 1):
            result = await run_once(agent, item["request"], live=True, max_llm_calls=MAX_LLM_CALLS)
            used = [e for e in EXPERTS if result["llm_calls"].get(e)]
            rows.append(
                {
                    "id": item["id"],
                    "repeat": repeat,
                    "needed": item["needed"],
                    "experts": used,
                    "repeated": sum(max(0, result["llm_calls"].get(e, 0) - 1) for e in EXPERTS),
                    "call_limit": result["call_limit"],
                    "exact": sorted(used) == sorted(item["needed"]),
                    "llm_calls": sum(result["llm_calls"].values()),
                    "tokens": sum(result["tokens"].values()),
                    "seconds": result["seconds"],
                    "answer": result["trace"][-1]["text"],
                    "trace": result["trace"],
                }
            )
            print({k: v for k, v in rows[-1].items() if k not in ("answer", "trace")}, flush=True)
            (HERE / "coordinator.json").write_text(
                json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    return rows


def main() -> None:
    requests = json.loads((HERE / "coordinator_requests.json").read_text(encoding="utf-8"))
    asyncio.run(experiment(build_coordinator(build_model(temperature=0.7)), requests))


if __name__ == "__main__":
    main()
