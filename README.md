# SWEDive

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
[![MIT + NO CLAUDE License (MITNC-1.0)](https://img.shields.io/badge/license-MITNC--1.0-red.svg)](LICENSE)
![LLM](https://img.shields.io/badge/LLM-OpenAI%20%7C%20Anthropic-orange.svg)
![Docker](https://img.shields.io/badge/docker-required-2496ED.svg?logo=docker&logoColor=white)

**A multimodal code agent that works together with web use agent.**
Give an frontier agent a reliable tool to visually verify its code changes in a live browser environment.

- **Multimodal** — captures browser screenshots and feeds them directly into the agent's context for visual verification
- **Dual-agent collaboration** — a Code Agent fixes issues in a sandboxed Docker environment while a Web Agent visually verifies the result in a live browser
- **Extensible tool system** — drop in any `Tool` subclass; built-in tools cover shell execution, browser control, and cross-agent delegation

![SWEDive](docs/images/swedive.png)

---

## Setup

### Prerequisites

- Python 3.10+
- [Docker](https://docs.docker.com/get-docker/)

### Install

```bash
pip install -e .
pip install -e ".[dev]"      # includes pytest, pytest-mock, ruff
playwright install chromium  # required for WebAgent
```
### Run tests

```bash
pytest                  # run all tests
pytest -v               # verbose output
pytest -k test_name     # run a single test by name
```

---

## Running the General-Purpose Agent

`run_agent.py` runs SWEDive on any task you describe. The agent executes inside a Docker container with a randomly assigned (or user-specified) host port forwarded, and optionally accepts images alongside the task description.

```bash
# Basic usage
python run_agent.py --task "Fix the off-by-one error in src/parser.js"

# Mount a custom Docker image and working directory
python run_agent.py --docker myproject:latest --workdir /app --task "Add dark mode support"

# Attach images (local files or URLs)
python run_agent.py --task "Reproduce the layout issue shown in the screenshot" --images bug.png

# Pin the forwarded port
python run_agent.py --task "..." --port 3000
```

Use `configs/examples/general_purpose.yaml` as a starting config:

```bash
cp configs/examples/general_purpose.yaml config.yaml  # then fill in api_key
```

JSON trajectory logs are saved under `logs/` by default.

---

## Running SWE-bench Multimodal

`run_swebench_multimodal.py` evaluates SWEDive on the [SWE-bench Multimodal](https://huggingface.co/datasets/SWE-bench/SWE-bench_Multimodal) dataset.

```bash
# Run all test instances
python run_swebench_multimodal.py --config config.yaml

# Run specific instances
python run_swebench_multimodal.py --config config.yaml --instance-ids django__django-1234 flask__flask-5678

# Run on the dev split
python run_swebench_multimodal.py --config config.yaml --split dev
```

Use `configs/examples/swebench_multimodal.yaml` as a starting config:

```bash
cp configs/examples/swebench_multimodal.yaml config.yaml  # then fill in api_key
```

JSON trajectory logs are saved under `logs/<instance_id>/` by default.

For a no-grid ablation, use `configs/examples/swebench_multimodal_no_grid.yaml` as
the starting config. It sets `web_agent.enable_grid: false` and replaces the
grid-related coordinate instructions with instructions to estimate coordinates
from the screenshot and viewport dimensions. The browser omits the `grid` and
`grid_spacing` tool parameters and never draws a grid, even if the model requests
one. Existing configs default to `enable_grid: true`.

Keep the same model, temperature, and step limits as your baseline, and use a
separate log directory and predictions file for each experiment. To start or
resume a no-grid run on the official test split:

```bash
mkdir -p logs/no_grid
touch logs/no_grid/predictions.jsonl
python run_swebench_multimodal.py --config config.yaml --split test --workers 3 \
  --resume logs/no_grid/predictions.jsonl
```

The runner generates patches; score the resulting predictions with the
SWE-bench evaluation harness separately.
