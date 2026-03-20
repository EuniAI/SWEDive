from __future__ import annotations

import json

import openai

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

    def _do_chat(self, messages: list[AnyMessage], tools: list[Tool]) -> AssistantMessage:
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

        return AssistantMessage(content=choice.content, tool_calls=tool_calls)

    @staticmethod
    def _convert_content(content: Content) -> str | list:
        """Translate a Content object to OpenAI Chat Completions format."""
        if not content.images:
            return content.text
        blocks: list = [{"type": "text", "text": content.text}] if content.text else []
        for b64 in content.images:
            blocks.append(
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
            )
        return blocks

    @staticmethod
    def _convert_message(msg: AnyMessage) -> dict:
        if isinstance(msg, ToolMessage):
            tr = msg.tool_result
            # OpenAI tool messages are text-only; images cannot be carried here.
            return {
                "role": "tool",
                "tool_call_id": tr.tool_call_id,
                "content": tr.content.text,
            }

        if isinstance(msg, AssistantMessage):
            result: dict = {"role": "assistant"}
            if msg.content is not None:
                result["content"] = msg.content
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

        if isinstance(msg, UserMessage):
            return {"role": "user", "content": OpenAIClient._convert_content(msg.content)}

        if isinstance(msg, SystemMessage):
            return {"role": "system", "content": msg.content}

        raise ValueError(f"Unexpected message type: {type(msg)}")
