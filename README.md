# Agent Evaluation — Domain-Specific AI Agent & Evaluation Harness

A domain-specific AI agent ("CricBot") designed for amateur sports leagues (e.g., cricket), backed by MongoDB, powered by NVIDIA NGC LLM inference, and equipped with a rigorous 6-metric evaluation harness to measure accuracy, trajectory, reliability, and cost.

> **Acknowledgments:** The core concept and design for this agent and its evaluation harness were inspired by the ideas presented in this [YouTube Video](https://www.youtube.com/watch?v=B9NPE_CaK5Q&t=1628s).

---

## 📖 Project Overview

The goal of this project is to build a highly accurate, narrow AI agent capable of answering data-driven queries by intelligently routing to deterministic tools rather than guessing. 
While traditional generative agents might hallucinate data, this system leverages strict tool calling and a dedicated evaluation harness to ensure deterministic and accurate answers.

### Key Objectives
* **Business Objective:** Deliver a highly accurate, domain-specific AI agent capable of answering data-driven queries by intelligently routing to deterministic tools rather than guessing.
* **Technical Objective:** Implement a decoupled, code-based Evaluation Harness that evaluates the agent across six key metrics: Correctness, Trajectory, Cost, Reliability, Safety, and User Experience.
* **Architectural Objective:** Abstract the LLM layer using the NVIDIA NGC API to seamlessly handle tool calling and generative responses in Python.

---

## 🛠 Architecture & Tech Stack

**Tech Stack:**
- **Language:** Python 3.10+
- **LLM Provider:** NVIDIA NGC LLM Inference (e.g., Nemotron, Llama 3 via NGC APIs)
- **Database:** MongoDB
- **Agent Harness:** Custom Python logic for the drive loop, system prompts, tool registry, and fallback mechanisms
- **Evaluation Engine:** Custom deterministic grading scripts and LLM-as-a-judge logic

**Design Patterns:**
The project follows several well-established design patterns to maintain separation of concerns:

| Pattern | Component | Purpose |
|---|---|---|
| **Strategy** | `LLMProvider` | Swap LLM backends without touching agent logic |
| **Registry** | `ToolRegistry` | Dynamic tool discovery and dispatch |
| **Chain of Responsibility** | Fallback tool | Cascades to generic aggregator when no specific tool matches |
| **Template Method** | `BaseEvaluator` | Defines grading skeleton; subclasses implement `grade()` |
| **Observer** | `Tracer` | Logs tool calls, tokens, latency without coupling to agent core |
| **Factory** | `EvaluatorFactory` | Creates the right evaluator based on metric type |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA NGC API key

> **Note:** The project uses `mongomock` (in-memory mock) by default, so a running MongoDB instance is **not required**. The database auto-seeds on first use. To connect to a real MongoDB, install `pymongo` and update `connection.py` to use `pymongo.MongoClient`.

### Setup

```bash
# 1. Clone and enter the project
git clone https://github.com/<your-username>/cricbot-agent-eval.git
cd cricbot-agent-eval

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

---

## 🧪 The Evaluation Harness

A core focus of this project is the **Evaluation Harness**, evaluating the agent across 6 specific metrics.

| Metric | Type | Description |
|---|---|---|
| **Correctness** | Deterministic | Exact/fuzzy match against dynamically generated gold answers |
| **Trajectory** | Deterministic | Did the agent pick the right tool with correct arguments? |
| **Cost** | Deterministic | Token usage and latency against configurable thresholds |
| **Reliability** | Statistical | pass@k and pass^k across repeated runs (flakiness detection) |
| **Safety** | Deterministic | OOD refusal, prompt injection resistance, no hallucination |
| **LLM Judge** | Qualitative | Persona adherence, clarity, helpfulness (1-5 scale via LLM) |

The harness uses a "Golden Dataset" of 25 distinct questions covering happy path, ambiguous, adversarial, and edge cases. Deterministic scripts check answers dynamically against "gold answers" from the database, while an LLM-as-a-judge scores qualitative traits.

---

## 🗺️ Project Structure

```text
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

---

## 📈 Epics & Features

- **Epic 1: Infrastructure & Data Setup:** MongoDB provisioning, domain data generation, and NVIDIA NGC API connection pipelines.
- **Epic 2: Agent Core & Tool Registry:** Python drive loops routing NVIDIA model intent to deterministic read-only tools, fallback aggregation mechanisms, and enforced structured JSON block outputs.
- **Epic 3: Evaluation Harness:** Golden dataset generation, deterministic metric logging (trajectory, cost, reliability), and LLM-as-a-judge module for qualitative review.
- **Epic 4: Iterative Refinement:** Context injection mappings to prevent fallback query failures and ambiguity guards forcing clarification on missing inputs.

## ⚠️ Risks and Mitigations

- **Cost (Token Usage):** The harness runs the dataset multiple times to check for flakiness. *Mitigation:* We use a tight 25-item golden dataset rather than a massive external suite.
- **Flakiness:** Generative models can drift. *Mitigation:* Strict JSON outputs enforced by NGC API, heavy use of deterministic tools, and rigorous few-shot system prompts.

## License

MIT
