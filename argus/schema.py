from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolResult:
    tool_call_id: str
    output: str | list


@dataclass
class Message:
    role: str  # "system", "user", "assistant", "tool"
    content: str | list | None = None  # list for multimodal content blocks
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_result: ToolResult | None = None

    # Convenience constructors

    @classmethod
    def system(cls, content: str) -> Message:
        return cls(role="system", content=content)

    @classmethod
    def user(cls, content: str | list) -> Message:
        return cls(role="user", content=content)

    @classmethod
    def assistant(
        cls, content: str | None = None, tool_calls: list[ToolCall] | None = None
    ) -> Message:
        return cls(role="assistant", content=content, tool_calls=tool_calls or [])

    @classmethod
    def tool(cls, tool_call_id: str, output: str | list) -> Message:
        return cls(role="tool", tool_result=ToolResult(tool_call_id=tool_call_id, output=output))

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a dict, omitting None/empty fields."""
        d: dict[str, Any] = {"role": self.role}
        if self.content is not None:
            d["content"] = self.content
        if self.tool_calls:
            d["tool_calls"] = [asdict(tc) for tc in self.tool_calls]
        if self.tool_result is not None:
            d["tool_result"] = asdict(self.tool_result)
        return d
