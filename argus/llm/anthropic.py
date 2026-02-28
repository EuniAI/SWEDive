from __future__ import annotations

import json

import anthropic

from argus.llm.base import LLMClient
from argus.schema import Message, ToolCall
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

    def _do_chat(self, messages: list[Message], tools: list[Tool]) -> Message:
        system = None
        api_messages = []
        for m in messages:
            if m.role == "system":
                system = m.content
            else:
                api_messages.append(self._convert_message(m))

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

        return Message.assistant(
            content=content_text or None,
            tool_calls=tool_calls,
        )

    @staticmethod
    def _convert_content(content: str | list | None) -> str | list:
        """Translate internal content blocks to Anthropic Messages format."""
        if not isinstance(content, list):
            return content or ""
        out = []
        for block in content:
            t = block.get("type")
            if t == "text":
                out.append({"type": "text", "text": block["text"]})
            elif t == "image":
                url = block["image"]["url"]
                if url.startswith("data:"):
                    # data:<media_type>;base64,<data>
                    header, data = url.split(",", 1)
                    media_type = header.split(":")[1].split(";")[0]
                    out.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": data,
                            },
                        }
                    )
                else:
                    out.append({"type": "image", "source": {"type": "url", "url": url}})
            else:
                out.append(block)
        return out

    @staticmethod
    def _convert_tool(tool: Tool) -> dict:
        return {
            "name": tool.name,
            "description": tool.description,
            "input_schema": tool.parameters,
        }

    @staticmethod
    def _convert_message(msg: Message) -> dict:
        if msg.role == "tool" and msg.tool_result:
            output = msg.tool_result.output
            if isinstance(output, list):
                content_value = AnthropicClient._convert_content(output)
            else:
                content_value = output
            return {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": msg.tool_result.tool_call_id,
                        "content": content_value,
                    }
                ],
            }

        if msg.role == "assistant" and msg.tool_calls:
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

        return {"role": msg.role, "content": AnthropicClient._convert_content(msg.content)}
