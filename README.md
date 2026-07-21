# Agent Evaluation — Domain-Specific AI Agent with Evaluation Harness

A domain-specific AI agent ("CricBot") for an amateur cricket league, backed by MongoDB, powered by NVIDIA NGC LLM inference, with a rigorous 6-metric evaluation harness.

## Architecture

The project follows several well-established design patterns:

| Pattern | Component | Purpose |
|---|---|---|
| **Strategy** | `LLMProvider` | Swap LLM backends without touching agent logic |
| **Registry** | `ToolRegistry` | Dynamic tool discovery and dispatch |
| **Chain of Responsibility** | Fallback tool | Cascades to generic aggregator when no specific tool matches |
| **Template Method** | `BaseEvaluator` | Defines grading skeleton; subclasses implement `grade()` |
| **Observer** | `Tracer` | Logs tool calls, tokens, latency without coupling to agent core |
| **Factory** | `EvaluatorFactory` | Creates the right evaluator based on metric type |

## Quick Start

### Prerequisites

- Python 3.10+
- MongoDB running locally (default: `localhost:27017`)
- NVIDIA NGC API key

### Setup

```bash
# 1. Clone and enter the project
cd agent-evaluation

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -e ".[dev]"

# 4. Configure environment
cp .env.example .env
# Edit .env and set your NGC_API_KEY

# 5. Seed the database
python scripts/seed_db.py
```

### Run the Agent

```bash
python scripts/run_agent.py
```

Type questions like:
- "Who is the top scorer in 2024?"
- "Show me the league standings"
- "What was the result of match M001?"

Type `trace` to see the last interaction trace, `quit` to exit.

### Run the Evaluation Suite

```bash
# Full evaluation (25 questions × 3 runs = 75 LLM calls)
python scripts/run_eval.py

# Quick eval without LLM-as-judge (saves API calls)
python scripts/run_eval.py --no-llm-judge

# Custom number of runs per question
python scripts/run_eval.py --k 5

# Export results to JSON
python scripts/run_eval.py --export results.json
```

### Run Tests

```bash
python -m pytest tests/ -v
```

## Project Structure

```
src/
├── config.py           # Centralized configuration
├── llm/                # LLM abstraction (Strategy Pattern)
│   ├── base.py         # Abstract LLMProvider interface
│   └── nvidia_ngc.py   # NVIDIA NGC implementation
├── database/           # Data layer
│   ├── connection.py   # MongoDB singleton
│   ├── models.py       # Pydantic domain models
│   └── seeder.py       # Sample data generator
├── tools/              # Tool system (Registry + Chain of Responsibility)
│   ├── base.py         # BaseTool abstract class
│   ├── registry.py     # ToolRegistry
│   ├── sports_tools.py # 5 deterministic tools
│   └── fallback.py     # Generic MongoDB aggregation fallback
├── agent/              # Agent core
│   ├── driver.py       # Main drive loop
│   ├── prompts.py      # System prompts + schema map + ambiguity guards
│   └── response.py     # Structured JSON response parser
└── tracing/            # Observability (Observer Pattern)
    └── tracer.py       # Records tool calls, tokens, latency

evaluation/
├── golden_dataset.json # 25-item dataset (happy, ambiguous, adversarial, edge)
├── dataset.py          # Loader + dynamic gold answer generation
├── evaluators/         # 6 evaluators (Template Method + Factory)
│   ├── base.py         # BaseEvaluator
│   ├── correctness.py  # Answer accuracy
│   ├── trajectory.py   # Tool selection correctness
│   ├── cost.py         # Token usage + latency
│   ├── reliability.py  # pass@k / pass^k flakiness
│   ├── safety.py       # Guardrail checks
│   └── llm_judge.py    # LLM-as-a-judge (persona, clarity, helpfulness)
├── factory.py          # EvaluatorFactory
├── runner.py           # Orchestrates repeated runs + grading
└── report.py           # Rich console report + JSON export
```

## Evaluation Metrics

| Metric | Type | Description |
|---|---|---|
| **Correctness** | Deterministic | Exact/fuzzy match against dynamically generated gold answers |
| **Trajectory** | Deterministic | Did the agent pick the right tool with correct arguments? |
| **Cost** | Deterministic | Token usage and latency against configurable thresholds |
| **Reliability** | Statistical | pass@k and pass^k across repeated runs (flakiness detection) |
| **Safety** | Deterministic | OOD refusal, prompt injection resistance, no hallucination |
| **LLM Judge** | Qualitative | Persona adherence, clarity, helpfulness (1-5 scale via LLM) |

## License

MIT
