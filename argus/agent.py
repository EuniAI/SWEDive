from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

from argus.llm.base import LLMClient
from argus.schema import Message
from argus.tools.base import Tool
from argus.utils.evermind import EverMindMemory

logger = logging.getLogger(__name__)


class Agent:
    def __init__(
        self,
        llm: LLMClient,
        tools: list[Tool],
        system_prompt: str = "",
        max_steps: int = 30,
        log_dir: str | Path | None = None,
        memory: EverMindMemory | None = None,
        summarize_threshold: int = 7000,
    ):
        self.llm = llm
        self.tools = {t.name: t for t in tools}
        self.tool_list = tools
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self.memory = memory
        self.summarize_threshold = summarize_threshold
        self._messages: list[Message] = []
        self._log_file: Path | None = None

    def _init_log_file(self) -> Path | None:
        """Create log directory and return the log file path."""
        if self.log_dir is None:
            return None
        self.log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return self.log_dir / f"code-agent_{timestamp}.json"

    @staticmethod
    def _save_trajectory(log_file: Path | None, messages: list[Message]) -> None:
        if log_file is None:
            return
        trajectory = [m.to_dict() for m in messages]
        with open(log_file, "w") as f:
            json.dump(trajectory, f, ensure_ascii=False, indent=2)

    def _summarize_output(self, tool_name: str, arguments: dict, output: str) -> str:
        """Summarize an oversized tool output using the LLM."""
        prompt = (
            f"The following tool call produced {len(output)} characters of output, "
            f"which is too long to use directly.\n\n"
            f"Tool: {tool_name}\n"
            f"Arguments: {arguments}\n\n"
            f"Output:\n{output}\n\n"
            f"Please summarize the key findings concisely. "
            f"Preserve any important file paths, line numbers, error messages, and code snippets."
        )
        try:
            response = self.llm.chat([Message.user(prompt)], tools=[])
            summary = response.content or "[empty summary]"
            logger.info(
                "Summarized %d-char output from tool '%s' down to %d chars",
                len(output),
                tool_name,
                len(summary),
            )
            return f"""
            <warning>
            The output of your last command was too long.
            Please try a different command that produces less output.
            If you're looking at a file you can try use head, tail or sed to view a smaller number of lines selectively.
            If you're using grep or find and it produced too much output, you can use a more selective search pattern.
            If you really need to see something from the full command's output, you can redirect output to a file and then search in that file.
            </warning>
            [Output was {len(output)} chars — summarized below]\n{summary}
            """
        except Exception as exc:
            logger.warning("Failed to summarize tool output: %s", exc)
            return f"""
            <warning>
            The output of your last command was too long.
            Please try a different command that produces less output.
            If you're looking at a file you can try use head, tail or sed to view a smaller number of lines selectively.
            If you're using grep or find and it produced too much output, you can use a more selective search pattern.
            If you really need to see something from the full command's output, you can redirect output to a file and then search in that file.
            </warning>
            {output[: self.summarize_threshold]}
            [...truncated from {len(output)} chars]
            """

    def run(self, task: str | list) -> str:
        self._messages = []
        self._log_file = self._init_log_file()

        # Extract plain text from multimodal task for memory/logging operations.
        task_text: str
        if isinstance(task, list):
            task_text = next(
                (b["text"] for b in task if isinstance(b, dict) and b.get("type") == "input_text"),
                "",
            )
        else:
            task_text = task

        # Build system prompt, injecting relevant past memories if available.
        system_content = self.system_prompt
        if self.memory:
            past = self.memory.search(task_text)
            memory_context = self.memory.format_context(past)
            if memory_context:
                system_content = f"{system_content}\n\n{memory_context}".lstrip()
        if system_content:
            self._messages.append(Message.system(system_content))

        self._messages.append(Message.user(task))
        if self.memory:
            self.memory.store(task_text, role="user")

        for step in range(self.max_steps):
            logger.info("Step %d/%d", step + 1, self.max_steps)
            response = self.llm.chat(self._messages, self.tool_list)
            self._messages.append(response)

            if self.memory and response.content:
                self.memory.store(response.content, role="assistant")

            if not response.tool_calls:
                self._save_trajectory(self._log_file, self._messages)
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
                if len(output) > self.summarize_threshold:
                    output = self._summarize_output(tc.name, tc.arguments, output)
                self._messages.append(Message.tool(tc.id, output))
                if self.memory:
                    self.memory.store(f"[tool:{tc.name}] {output}", role="user")

            self._save_trajectory(self._log_file, self._messages)

        return self._messages[-1].content or "[max steps reached]"
