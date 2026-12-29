# lab03-mas

Лабораторна робота № 3: мультиагентна система на Google ADK 2.x.
Варіант 7 «Тріаж баг-репортів». Автор: Кобецький Артем Денисович, ПЗПІ-23-4.

Чотири LLM-агенти (reproducer, classifier, impact_analyst, triage_lead) перетворюють
звернення користувача на картку дефекту: кроки відтворення, severity, priority, вплив.

| Каталог | Що в ньому |
|---|---|
| `triage-team/app/` | схеми, агенти, вузли, граф, базова лінія, координатор |
| `triage-team/eval/` | звернення, експеримент, сліпа оцінка; `v1` – перший прогін |
| `triage-team/tests/unit/` | тести з підмінною моделлю, мережа не потрібна |
| `traces/` | трасування справжніх запусків |
| `logs/` | журнали запусків |
| `report/` | звіт |
| `MAS-CARD.md` | паспорт системи |

## Запуск

Потрібні uv та Ollama. Ключ API не потрібен.

```bash
ollama pull qwen3.5:4b
cd triage-team && cp .env.example .env && uv sync
uv run pytest -q tests/unit
uv run python run_cli.py "текст звернення"            # --mode solo, --mode coordinator
uv run python run_cli.py "текст звернення" --human    # підтвердження S1 і S2 людиною
agents-cli playground
```
