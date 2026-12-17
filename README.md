# SWEDive

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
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

---

## Long-term Memory

SWEDive optionally integrates with [EverMemOS](https://github.com/EverMind-AI/EverMemOS) for memory across runs. When enabled, the agent retrieves relevant past interactions and injects them into the system prompt before each run, then stores the new interaction afterward.

Enable with `enable_memory: true` under `agent:` in `config.yaml`.

## Architecture

```
swedive/
├── agent.py          # Agent loop: maintains history, dispatches tool calls
├── web_agent.py      # WebAgent: browser-controlling verification agent
├── config.py         # Config dataclasses: AgentConfig, WebAgentConfig (each with a nested LLMConfig and MemoryConfig)
├── data/
│   ├── message.py    # Provider-agnostic types: SystemMessage, UserMessage, AssistantMessage, ToolMessage, ToolCall, ToolResult
│   └── content.py    # Content dataclass (text + base64 images)
├── llm/
│   ├── base.py       # LLMClient ABC with exponential-backoff retry
│   ├── openai.py     # OpenAI function-calling implementation
│   └── anthropic.py  # Anthropic tool_use implementation
├── tools/
│   ├── base.py           # Tool ABC
│   ├── shell.py          # Persistent bash session inside a Docker container
│   ├── browser.py        # BrowserTool: Playwright-based headless browser; actions: navigate, screenshot (grid overlay), click, dblclick, hover, drag_and_drop, type, press, scroll, reload, get_text, get_console_logs, get_element_bounds
│   ├── ask_web_agent.py  # AskWebAgentTool: lets the code agent delegate to WebAgent
│   └── checklist.py      # ChecklistTool: stateful in-run task planner
└── utils/
    └── evermind.py   # EverMind long-term memory client
```

`Agent.run()` calls `LLMClient.chat()` each step and dispatches any `ToolCall` objects to the matching `Tool.execute()`. The loop ends when the LLM replies without tool calls or `max_steps` is reached. **ShellTool** maintains a persistent bash session via `pexpect` — environment variables and working directory changes persist across calls. A host port is forwarded from the container and injected into the task prompt so the agent knows where to bind services.

### Browser action observations

Page-changing browser actions (navigation, click, hover, typing, key presses,
scrolling, dragging, and reload) automatically return a screenshot. WebAgent
executes at most one such action per model turn; additional actions receive a
skipped result so the model can reconsider them after seeing the new screen.

Each screenshot includes an `observation_id`, URL, viewport, and `wait_status` in
its text metadata. Pass the latest `observation_id` with an interaction to reject
coordinates based on an older observation. This checks observation ordering,
not whether the page has changed autonomously since capture.

The default visual wait samples screenshots until pixels remain unchanged for
0.3 seconds, with a 2-second budget. These values can be set through
`BrowserTool(settle_timeout=2.0, stable_for=0.3)`. On timeout, the latest captured
frame is returned with `wait_status: timeout`; if capture fails throughout the
budget, the result explicitly reports that no observation is available. Actions
are not automatically retried. Visual stability does not prove application
completion, so inspect the result and request a fresh screenshot when necessary.
Explicit screenshots remain available for grid overlays and additional evidence.

### Evidence-backed verification results

`WebAgent.run()` now returns a JSON string rather than free-form prose.
`run_with_screenshot()` retains its `(str, str | None)` signature, but its text is
that JSON verdict and its image is only the cited current screenshot.
`ask_web_agent` forwards the same result. Example:

```json
{
  "status": "pass",
  "reason": "verified",
  "summary": "Submitting the form displayed the success message.",
  "checks": [{"expected": "Success message", "observed": "Saved", "passed": true}],
  "evidence_ids": ["obs_12"]
}
```

A `pass` requires all checks to pass; a `fail` requires at least one failed check.
Both require nonempty checks and evidence IDs from the current run, including
the latest screenshot following the last page-changing action. Historical
observations may also be cited for comparison. Starting a new page action
invalidates the current final-image candidate, even if that action fails.

Malformed verdicts, unknown IDs, or missing current evidence trigger correction
within the existing step budget. `inconclusive` explicitly means unverified;
its reason distinguishes `insufficient_evidence`, `navigation_failed`,
`max_steps_reached`, `llm_error`, and `call_limit_reached` (the delegation limit).
A navigation error must be recovered by successful navigation/reload before a
pass/fail verdict is accepted. The validated result is also available as
`WebAgent.last_result` and saved in the trajectory.

These checks enforce evidence provenance and ordering, not the correctness of
the model's visual interpretation or completeness of its chosen checks.
