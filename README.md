# Argus

A minimal SWE-agent framework. Give an LLM tools and let it autonomously loop through tool calls to accomplish a goal.

## Install

```bash
pip install -e .
pip install -e ".[dev]"   # includes pytest, ruff
```

## Quick Start

Copy the config template and fill in your values:

```bash
cp config.example.yaml config.yaml
```

Then run on SWE-bench Multimodal:

```bash
python run_swebench_multimodal.py --config config.yaml
```

Or use the agent in code:

```python
from argus import Agent
from argus.config import Config
from argus.llm.openai import OpenAIClient
from argus.tools.shell import ShellTool

cfg = Config.from_yaml("config.yaml")
llm = OpenAIClient(model=cfg.llm.model, api_key=cfg.llm.api_key)
shell = ShellTool(image="ubuntu:22.04")
agent = Agent(llm=llm, tools=[shell], max_steps=cfg.agent.max_steps)
result = agent.run("List the files in /etc")
print(result)
shell.cleanup()
```

## Configuration

All settings are read from `config.yaml`. Copy `config.example.yaml` to get started. Missing keys fall back to the defaults shown below.

```yaml
llm:
  model: gpt-5
  api_key: ""
  base_url: ""        # leave empty for the default OpenAI endpoint

agent:
  max_steps: 30
  log_dir: logs/
  enable_memory: false
  system_prompt: |
    ...

memory:
  user_id: default
  base_url: http://localhost:1995/api/v1
  api_key: null
  retrieve_method: hybrid
  top_k: 5
```

You can also load configuration in code:

```python
from argus.config import Config
cfg = Config.from_yaml("config.yaml")
```

## Running SWE-bench Multimodal

`run_swebench_multimodal.py` runs Argus against the [SWE-bench Multimodal](https://huggingface.co/datasets/SWE-bench/SWE-bench_Multimodal) dataset:

```bash
# Run all test instances
python run_swebench_multimodal.py

# Run specific instances
python run_swebench_multimodal.py --instance-ids django__django-1234 flask__flask-5678

# Run on the dev split
python run_swebench_multimodal.py --split dev
```

Logs (JSON trajectory) are saved under `logs/<instance_id>/` by default.

## Long-term Memory (EverMind)

Argus integrates with [EverMemOS](https://github.com/EverMind-AI/EverMemOS) for long-term memory across runs. When enabled, the agent:

1. **Retrieves** relevant memories from past interactions and injects them into the system prompt before the first LLM call.
2. **Stores** each user message, assistant response, and tool result into EverMind after every step.

To enable, set `enable_memory: true` under `agent:` in `config.yaml`.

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

## Architecture

```
argus/
├── agent.py          # Agent main loop
├── config.py         # Configuration dataclasses (reads from config.yaml)
├── schema.py         # Message, ToolCall, ToolResult dataclasses
├── llm/
│   ├── base.py       # LLMClient ABC with retry logic
│   ├── openai.py     # OpenAI-compatible implementation
│   └── anthropic.py  # Anthropic implementation
├── tools/
│   ├── base.py       # Tool ABC
│   └── shell.py      # Shell execution inside Docker
└── utils/
    └── evermind.py   # EverMind memory client
```

The agent loop lives in `Agent.run()`. It maintains a conversation history, calls `LLMClient.chat()` each step, and dispatches `ToolCall` objects to the matching `Tool.execute()`. The loop runs until the LLM responds without tool calls or `max_steps` is reached.

**ShellTool** runs commands in a Docker container via `pexpect`. It maintains a persistent bash session across calls — environment variables and working directory changes persist. Port 8080 is forwarded from the container to localhost. Call `cleanup()` to remove the container.

## License

MIT
