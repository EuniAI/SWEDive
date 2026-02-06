# Argus

A minimal SWE-agent implementation. Give an LLM tools and let it autonomously loop through tool calls to accomplish a goal.

## Install

```bash
pip install -e .
```

## Quick Start

```python
from argus import Agent
from argus.llm.openai import OpenAIClient
from argus.tools.shell import ShellTool
from argus.tools.file import FileReadTool, FileWriteTool

llm = OpenAIClient(model="gpt-4o")
agent = Agent(
    llm=llm,
    tools=[ShellTool(), FileReadTool(), FileWriteTool()],
    system_prompt="You are a helpful coding assistant.",
)
result = agent.run("List all Python files in the current directory")
print(result)
```

Using Anthropic:

```python
from argus.llm.anthropic import AnthropicClient

llm = AnthropicClient(model="claude-sonnet-4-5-20250929")
agent = Agent(llm=llm, tools=[ShellTool()])
result = agent.run("What OS is this?")
```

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
├── schema.py         # Message, ToolCall, ToolResult dataclasses
├── llm/
│   ├── base.py       # LLMClient ABC with retry logic
│   ├── openai.py     # OpenAI implementation
│   └── anthropic.py  # Anthropic implementation
└── tools/
    ├── base.py       # Tool ABC
    ├── shell.py      # Shell command execution
    └── file.py       # File read/write
```

## License

MIT
