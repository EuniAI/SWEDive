from __future__ import annotations

import logging

from argus.llm.base import LLMClient
from argus.schema import Message
from argus.tools.base import Tool

logger = logging.getLogger(__name__)


class Agent:
    def __init__(
        self,
        llm: LLMClient,
        tools: list[Tool],
        system_prompt: str = "",
        max_steps: int = 30,
    ):
        self.llm = llm
        self.tools = {t.name: t for t in tools}
        self.tool_list = tools
        self.system_prompt = system_prompt
        self.max_steps = max_steps

    def run(self, task: str) -> str:
        messages: list[Message] = []
        if self.system_prompt:
            messages.append(Message.system(self.system_prompt))
        messages.append(Message.user(task))

        for step in range(self.max_steps):
            logger.info("Step %d/%d", step + 1, self.max_steps)
            response = self.llm.chat(messages, self.tool_list)
            messages.append(response)

            if not response.tool_calls:
                return response.content or ""

            for tc in response.tool_calls:
                tool = self.tools.get(tc.name)
                if tool is None:
                    output = f"[error: unknown tool '{tc.name}']"
                else:
                    logger.info("Calling tool %s(%s)", tc.name, tc.arguments)
                    try:
                        output = tool.execute(**tc.arguments)
                    except Exception as exc:
                        output = f"[error: {exc}]"
                messages.append(Message.tool(tc.id, output))

        return messages[-1].content or "[max steps reached]"
