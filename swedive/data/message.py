from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, field
from typing import Any

from swedive.data.content import Content

# ---------------------------------------------------------------------------
# Tool primitives
# ---------------------------------------------------------------------------


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolResult:
    tool_call_id: str
    content: Content


# ---------------------------------------------------------------------------
# Base message
# ---------------------------------------------------------------------------


class BaseMessage(ABC):
    """Minimal contract every message type must satisfy."""

    role: str


# ---------------------------------------------------------------------------
# Concrete message types
# ---------------------------------------------------------------------------


@dataclass
class SystemMessage(BaseMessage):
    role: str = field(default="system", init=False)
    content: str = ""


@dataclass
class UserMessage(BaseMessage):
    role: str = field(default="user", init=False)
    content: Content = field(default_factory=Content)


@dataclass
class AssistantMessage(BaseMessage):
    role: str = field(default="assistant", init=False)
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass
class ToolMessage(BaseMessage):
    role: str = field(default="tool", init=False)
    tool_result: ToolResult = field(default_factory=lambda: ToolResult("", Content()))


# Convenience union type used in agent conversation histories.
AnyMessage = SystemMessage | UserMessage | AssistantMessage | ToolMessage
