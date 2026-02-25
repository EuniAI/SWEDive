# Argus

A minimal SWE-agent implementation. Give an LLM tools and let it autonomously loop through tool calls to accomplish a goal.

## Install

```bash
pip install -e .
```

## Quick Start

Copy the environment template and fill in your values:

```bash
cp .env.example .env
```

Then run the agent:

```bash
python main.py
```

## Configuration

All settings are read from a `.env` file in the project root (via `python-dotenv`). See `.env.example` for the full list. Values can also be overridden in code after constructing `Config()`.

| Variable              | Description                             | Default                        |
|-----------------------|-----------------------------------------|--------------------------------|
| `LLM_MODEL`           | Model name                              | `gpt-5`                        |
| `LLM_API_KEY`         | LLM API key                             | —                              |
| `LLM_BASE_URL`        | API base URL                            | —                              |
| `SHELL_DOCKER_IMAGE`  | Docker image for ShellTool              | —                              |
| `SHELL_WORKDIR`       | Working directory inside container      | `/testbed`                     |
| `AGENT_MAX_STEPS`     | Maximum agent loop steps                | `30`                           |
| `AGENT_LOG_DIR`       | Directory to save trajectory JSON files | `argus/logs/`                  |
| `AGENT_ENABLE_MEMORY` | Enable EverMind long-term memory        | `false`                        |
| `EVERMIND_USER_ID`    | EverMind user identifier                | `default`                      |
| `EVERMIND_BASE_URL`   | EverMind API base URL                   | `http://localhost:1995/api/v1` |
| `EVERMIND_API_KEY`    | EverMind API key (optional)             | —                              |

## Long-term Memory (EverMind)

Argus integrates with [EverMemOS](https://github.com/EverMind-AI/EverMemOS) for long-term memory across runs. When enabled, the agent:

1. **Retrieves** relevant memories from past interactions and injects them into the system prompt before the first LLM call.
2. **Stores** each user message, assistant response, and tool result into EverMind after every step.

To enable, set `AGENT_ENABLE_MEMORY=true` in `.env`.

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
├── config.py         # Configuration dataclasses (reads from .env)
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
