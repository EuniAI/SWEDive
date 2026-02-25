# Argus

A minimal SWE-agent implementation. Give an LLM tools and let it autonomously loop through tool calls to accomplish a goal.

## Install

```bash
pip install -e .
```

## Quick Start

Copy the config template and fill in your values:

```bash
cp config.example.yaml config.yaml
```

Then run the agent:

```bash
python main.py
```

## Configuration

All settings are read from `config.yaml` in the project root. Copy `config.example.yaml` to get started. Missing keys fall back to the defaults shown below.

```yaml
llm:
  model: gpt-5
  api_key: ""
  base_url: ""        # leave empty for the default OpenAI endpoint

shell:
  docker_image: ""    # e.g. swebench/sweb.eval.x86_64.django:latest
  workdir: /testbed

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

You can also construct `Config` directly in code:

```python
from argus.config import Config
cfg = Config.from_yaml("path/to/config.yaml")
```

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

## License

MIT
