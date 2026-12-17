from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from swedive.data.content import Content
from swedive.data.message import (
    AnyMessage,
    AssistantMessage,
    SystemMessage,
    ToolMessage,
    ToolResult,
    UserMessage,
)
from swedive.llm.base import LLMClient
from swedive.tools.base import Tool
from swedive.utils.evermind import EverMindMemory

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
        self._messages: list[AnyMessage] = []
        self._log_file: Path | None = None

    def _init_log_file(self) -> Path | None:
        if self.log_dir is None:
            return None
        self.log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return self.log_dir / f"code-agent_{timestamp}.json"

    def _save_trajectory(self, log_file: Path | None) -> None:
        if log_file is None:
            return
        with open(log_file, "w") as f:
            json.dump([asdict(m) for m in self._messages], f, ensure_ascii=False, indent=2)

    def _summarize_output(self, tool_name: str, arguments: dict, output: Content) -> Content:
        """Summarize an oversized tool text output using the LLM."""
        prompt = (
            f"The following tool call produced {len(output.text)} characters of output, "
            f"which is too long to use directly.\n\n"
            f"Tool: {tool_name}\n"
            f"Arguments: {arguments}\n\n"
            f"Output:\n{output.text}\n\n"
            f"Please summarize the key findings concisely. "
            f"Preserve any important file paths, line numbers, error messages, and code snippets."
        )
        warning = (
            "<warning>\n"
            "The output of your last command was too long.\n"
            "Please try a different command that produces less output.\n"
            "If you're looking at a file you can try use head, tail or sed to view a smaller number of lines selectively.\n"
            "If you're using grep or find and it produced too much output, you can use a more selective search pattern.\n"
            "If you really need to see something from the full command's output, you can redirect output to a file and then search in that file.\n"
            "</warning>\n"
        )
        try:
            response = self.llm.chat([UserMessage(content=Content(text=prompt))], tools=[])
            summary = response.content or "[empty summary]"
            logger.info(
                "Summarized %d-char output from tool '%s' down to %d chars",
                len(output.text),
                tool_name,
                len(summary),
            )
            return Content(
                text=f"{warning}[Output was {len(output.text)} chars — summarized below]\n{summary}",
                images=output.images,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to summarize tool output: %s", exc)
            truncated = output.text[: self.summarize_threshold]
            return Content(
                text=f"{warning}{truncated}\n[...truncated from {len(output.text)} chars]",
                images=output.images,
            )

    def run(self, task: Content) -> str:
        self._messages = []
        self._log_file = self._init_log_file()

        content = task

        # Build system prompt, injecting relevant past memories if available.
        system_content = self.system_prompt
        if self.memory:
            past = self.memory.search(content.text)
            memory_context = self.memory.format_context(past)
            if memory_context:
                system_content = f"{system_content}\n\n{memory_context}".lstrip()
        if system_content:
            self._messages.append(SystemMessage(content=system_content))

        self._messages.append(UserMessage(content=content))
        if self.memory:
            self.memory.store(content.text, role="user")

        for step in range(self.max_steps):
            logger.info("Step %d/%d", step + 1, self.max_steps)
            response = self.llm.chat(self._messages, self.tool_list)
            self._messages.append(response)

            if self.memory and response.content:
                self.memory.store(response.content, role="assistant")

            if not response.tool_calls:
                self._save_trajectory(self._log_file)
                return response.content or ""

            for tc in response.tool_calls:
                tool = self.tools.get(tc.name)
                if tool is None:
                    output = Content(text=f"[error: unknown tool '{tc.name}']")
                else:
                    logger.info("Calling tool %s(%s)", tc.name, tc.arguments)
                    try:
                        output = tool.execute(**tc.arguments)
                    except Exception as exc:  # noqa: BLE001
                        output = Content(text=f"[error: {exc}]")

                if len(output.text) > self.summarize_threshold:
                    output = self._summarize_output(tc.name, tc.arguments, output)

                self._messages.append(
                    ToolMessage(tool_result=ToolResult(tool_call_id=tc.id, content=output))
                )

                if self.memory:
                    self.memory.store(f"[tool:{tc.name}] {output.text}", role="user")

            self._save_trajectory(self._log_file)

        last = self._messages[-1]
        return last.content if isinstance(last, AssistantMessage) else "[max steps reached]"
