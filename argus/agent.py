from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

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
        log_dir: str | Path | None = None,
    ):
        self.llm = llm
        self.tools = {t.name: t for t in tools}
        self.tool_list = tools
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.log_dir = Path(log_dir) if log_dir is not None else None

    def _init_log_file(self) -> Path | None:
        """Create log directory and return the log file path."""
        if self.log_dir is None:
            return None
        self.log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return self.log_dir / f"run_{timestamp}.json"

    @staticmethod
    def _save_trajectory(log_file: Path | None, messages: list[Message]) -> None:
        if log_file is None:
            return
        trajectory = [m.to_dict() for m in messages]
        with open(log_file, "w") as f:
            json.dump(trajectory, f, ensure_ascii=False, indent=2)

    def run(self, task: str) -> str:
        log_file = self._init_log_file()

        messages: list[Message] = []
        if self.system_prompt:
            messages.append(Message.system(self.system_prompt))
        messages.append(Message.user(task))

        for step in range(self.max_steps):
            logger.info("Step %d/%d", step + 1, self.max_steps)
            response = self.llm.chat(messages, self.tool_list)
            messages.append(response)

            if not response.tool_calls:
                self._save_trajectory(log_file, messages)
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

        self._save_trajectory(log_file, messages)
        return messages[-1].content or "[max steps reached]"
