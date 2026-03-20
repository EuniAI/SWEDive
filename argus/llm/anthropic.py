from __future__ import annotations

import json

import anthropic

from argus.data.content import Content
from argus.data.message import (
    AnyMessage,
    AssistantMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from argus.llm.base import LLMClient
from argus.tools.base import Tool


class AnthropicClient(LLMClient):
    def __init__(
        self,
        model: str = "claude-sonnet-4-5-20250929",
        api_key: str | None = None,
        base_url: str | None = None,
        max_tokens: int = 4096,
        temperature: float | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.client = anthropic.Anthropic(api_key=api_key, base_url=base_url)

    def _convert_messages(self, messages: list[AnyMessage]) -> tuple[list[dict], str | None]:
        system: str | None = None
        api_messages: list[dict] = []
        i = 0
        while i < len(messages):
            m = messages[i]
            if isinstance(m, SystemMessage):
                system = m.content
                i += 1
            elif isinstance(m, ToolMessage):
                # Anthropic requires all tool results from one assistant turn to be
                # batched into a single user message with multiple tool_result blocks.
                # Consecutive ToolMessages that are separate user messages would
                # violate the alternating-role constraint and cause an API error.
                blocks: list[dict] = []
                while i < len(messages) and isinstance(messages[i], ToolMessage):
                    tr = messages[i].tool_result
                    blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tr.tool_call_id,
                            "content": AnthropicClient._convert_content(tr.content),
                        }
                    )
                    i += 1
                api_messages.append({"role": "user", "content": blocks})
            else:
                api_messages.append(self._convert_message(m))
                i += 1
        return api_messages, system

    def _do_chat(self, messages: list[AnyMessage], tools: list[Tool]) -> AssistantMessage:
        api_messages, system = self._convert_messages(messages)

        api_tools = [self._convert_tool(t) for t in tools] if tools else []

        kwargs: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": api_messages,
        }
        if system:
            kwargs["system"] = system
        if api_tools:
            kwargs["tools"] = api_tools
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature

        response = self.client.messages.create(**kwargs)

        content_text = ""
        tool_calls = []
        for block in response.content:
            if block.type == "text":
                content_text += block.text
            elif block.type == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block.id,
                        name=block.name,
                        arguments=block.input
                        if isinstance(block.input, dict)
                        else json.loads(block.input),
                    )
                )

        return AssistantMessage(content=content_text or None, tool_calls=tool_calls)

    @staticmethod
    def _convert_content(content: Content) -> str | list:
        """Translate a Content object to Anthropic Messages format."""
        if not content.images:
            return content.text
        blocks: list = [{"type": "text", "text": content.text}] if content.text else []
        for b64 in content.images:
            blocks.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": b64},
                }
            )
        return blocks

    @staticmethod
    def _convert_tool(tool: Tool) -> dict:
        return {
            "name": tool.name,
            "description": tool.description,
            "input_schema": tool.parameters,
        }

    @staticmethod
    def _convert_message(msg: AnyMessage) -> dict:
        if isinstance(msg, ToolMessage):
            tr = msg.tool_result
            return {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tr.tool_call_id,
                        "content": AnthropicClient._convert_content(tr.content),
                    }
                ],
            }

        if isinstance(msg, AssistantMessage):
            content = []
            if msg.content:
                content.append({"type": "text", "text": msg.content})
            for tc in msg.tool_calls:
                content.append(
                    {
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.arguments,
                    }
                )
            return {"role": "assistant", "content": content}

        if isinstance(msg, UserMessage):
            return {"role": "user", "content": AnthropicClient._convert_content(msg.content)}

        # Should not be reached (SystemMessage is handled before this call)
        raise ValueError(f"Unexpected message type: {type(msg)}")
