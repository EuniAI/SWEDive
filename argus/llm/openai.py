from __future__ import annotations

import json

import openai

from argus.llm.base import LLMClient
from argus.schema import Message, ToolCall
from argus.tools.base import Tool


class OpenAIClient(LLMClient):
    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model = model
        self.temperature = temperature
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url)

    def _do_chat(self, messages: list[Message], tools: list[Tool]) -> Message:
        api_messages = [self._convert_message(m) for m in messages]
        api_tools = [t.to_schema() for t in tools] if tools else None

        kwargs: dict = {"model": self.model, "messages": api_messages}
        if api_tools:
            kwargs["tools"] = api_tools
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature

        response = self.client.chat.completions.create(**kwargs)
        choice = response.choices[0].message

        tool_calls = []
        if choice.tool_calls:
            for tc in choice.tool_calls:
                tool_calls.append(
                    ToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=json.loads(tc.function.arguments),
                    )
                )

        return Message.assistant(content=choice.content, tool_calls=tool_calls)

    @staticmethod
    def _convert_content(content: str | list) -> str | list:
        """Translate internal content blocks to OpenAI Chat Completions format."""
        if isinstance(content, str):
            return content
        out = []
        for block in content:
            t = block.get("type")
            if t == "text":
                out.append({"type": "text", "text": block["text"]})
            elif t == "image":
                out.append({"type": "image_url", "image_url": {"url": block["image"]["url"]}})
            else:
                out.append(block)
        return out

    @staticmethod
    def _convert_message(msg: Message) -> dict:
        if msg.role == "tool" and msg.tool_result:
            output = msg.tool_result.output
            if isinstance(output, list):
                # OpenAI tool messages only support text; extract text parts only
                text_parts = [
                    b["text"] for b in output if isinstance(b, dict) and b.get("type") == "text"
                ]
                content = " ".join(text_parts)
            else:
                content = output
            return {
                "role": "tool",
                "tool_call_id": msg.tool_result.tool_call_id,
                "content": content,
            }

        result: dict = {"role": msg.role}
        if msg.content is not None:
            result["content"] = OpenAIClient._convert_content(msg.content)

        if msg.tool_calls:
            result["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in msg.tool_calls
            ]

        return result
