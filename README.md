# Argus

A minimal SWE-agent framework. Give an LLM a set of tools and let it autonomously loop through tool calls to solve a goal.

---

## Install

```bash
pip install -e .
pip install -e ".[dev]"   # includes pytest, ruff
playwright install chromium # for WebAgent dependencies
```

## Quick Start

```bash
cp config.example.yaml config.yaml   # fill in your api_key
python run_swebench_multimodal.py --config config.yaml
```

Or drive the agent directly in code:

```python
from argus import Agent
from argus.config import Config
from argus.llm.openai import OpenAIClient
from argus.tools.shell import ShellTool

cfg = Config.from_yaml("config.yaml")
llm = OpenAIClient(model=cfg.agent.LLM.model, api_key=cfg.agent.LLM.api_key)
shell = ShellTool(image="ubuntu:22.04")
agent = Agent(llm=llm, tools=[shell], max_steps=cfg.agent.max_steps)

result = agent.run("List the files in /etc")
print(result)
shell.cleanup()
```

## Configuration

Copy `config.example.yaml` to `config.yaml` and edit as needed. All keys are optional and fall back to the defaults shown below.

```yaml
agent:
  max_steps: 30
  log_dir: logs/
  enable_memory: false
  system_prompt: |
    ...
  LLM:
    provider: openai    # "openai" | "anthropic"
    model: gpt-5
    api_key: ""         # or set via LLM_API_KEY env var
    base_url: ""        # leave empty for the default endpoint
    temperature: null   # null = provider default; e.g. 0.0 for deterministic output
  Memory:
    user_id: default
    base_url: http://localhost:1995/api/v1
    api_key: null
    retrieve_method: hybrid
    top_k: 5

web_agent:
  headless: true
  max_steps: 20
  log_dir: logs/
  LLM:
    provider: openai
    model: gpt-5
    api_key: ""
    base_url: ""
    temperature: null
  Memory:
    user_id: default
    base_url: http://localhost:1995/api/v1
    api_key: null
    retrieve_method: hybrid
    top_k: 5
```

## Running SWE-bench Multimodal

`run_swebench_multimodal.py` evaluates Argus on the [SWE-bench Multimodal](https://huggingface.co/datasets/SWE-bench/SWE-bench_Multimodal) dataset.

```bash
# Run all test instances
python run_swebench_multimodal.py

# Run specific instances
python run_swebench_multimodal.py --instance-ids django__django-1234 flask__flask-5678

# Run on the dev split
python run_swebench_multimodal.py --split dev
```

JSON trajectory logs are saved under `logs/<instance_id>/` by default.

## Web Verification Agent

`WebAgent` is a browser-controlling agent that uses [Playwright](https://playwright.dev/python/) to verify issue reproductions. After the main agent applies a patch, `WebAgent` navigates to `http://localhost:8080`, takes screenshots, and returns a `REPRODUCED` / `NOT_REPRODUCED` verdict.

```python
from argus import WebAgent
from argus.llm.openai import OpenAIClient

llm = OpenAIClient(model="gpt-5", api_key="...")
agent = WebAgent(llm=llm, headless=True, max_steps=20)
verdict = agent.run("Does the login page show a 500 error?")
print(verdict)
```

`BrowserTool` (used internally by `WebAgent`) supports the following actions: `navigate`, `screenshot`, `click`, `type`, `scroll`, `get_text`. Screenshots are returned as base64-encoded PNG strings and automatically converted to multimodal messages.

## Adding Custom Tools

Subclass `Tool` and implement `execute`:

```python
from argus.tools.base import Tool

class GitStatusTool(Tool):
    name = "git_status"
    description = "Show the current git status."
    parameters = {"type": "object", "properties": {}, "required": []}

    def execute(self) -> str:
        import subprocess
        return subprocess.run(["git", "status"], capture_output=True, text=True).stdout
```

## Long-term Memory

Argus optionally integrates with [EverMemOS](https://github.com/EverMind-AI/EverMemOS) for memory across runs. When enabled, the agent retrieves relevant past interactions and injects them into the system prompt before each run, then stores the new interaction afterward.

Enable with `enable_memory: true` under `agent:` in `config.yaml`.

## Architecture

```
argus/
├── agent.py          # Agent loop: maintains history, dispatches tool calls
├── web_agent.py      # WebAgent: browser-controlling verification agent
├── config.py         # Config dataclasses (AgentConfig, WebAgentConfig, LLMConfig, MemoryConfig)
├── schema.py         # Provider-agnostic types: Message, ToolCall, ToolResult
├── llm/
│   ├── base.py       # LLMClient ABC with exponential-backoff retry
│   ├── openai.py     # OpenAI function-calling implementation
│   └── anthropic.py  # Anthropic tool_use implementation
├── tools/
│   ├── base.py       # Tool ABC
│   ├── shell.py      # Persistent bash session inside a Docker container
│   └── browser.py    # BrowserTool: Playwright-based headless browser control
└── utils/
    └── evermind.py   # EverMind long-term memory client
```

`Agent.run()` calls `LLMClient.chat()` each step and dispatches any `ToolCall` objects to the matching `Tool.execute()`. The loop ends when the LLM replies without tool calls or `max_steps` is reached. **ShellTool** maintains a persistent bash session via `pexpect` — environment variables and working directory changes persist across calls. Port 8080 is forwarded from the container to localhost.

## License

MIT
