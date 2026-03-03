from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

from argus.llm.base import LLMClient
from argus.llm.openai import OpenAIClient
from argus.schema import Message
from argus.tools.browser import SCREENSHOT_MARKER, BrowserTool

logger = logging.getLogger(__name__)


class WebAgent:
    """A browser-controlling agent that verifies issue reproductions via screenshots.

    The agent loop is identical to ``Agent`` with one key difference: when a tool
    call returns a screenshot (detected via ``SCREENSHOT_PNG_BASE64:`` prefix) the
    output is converted into a multimodal ``Message.tool()`` containing both a text
    block and an inline image block.  For OpenAI-based LLMs (which cannot carry
    images inside tool result messages) an additional ``Message.user()`` carrying
    the image is appended so the model can still see the screenshot.
    """

    def __init__(
        self,
        llm: LLMClient,
        system_prompt: str = "",
        max_steps: int = 20,
        log_dir: str | Path | None = None,
        headless: bool = True,
    ) -> None:
        self.llm = llm
        self.browser = BrowserTool(headless=headless)
        self.tools = {self.browser.name: self.browser}
        self.tool_list = [self.browser]
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.log_dir = Path(log_dir) if log_dir is not None else None
        # OpenAI tool messages cannot carry images; we send an extra user message instead.
        self._extra_image_as_user = isinstance(llm, OpenAIClient)
        self._messages: list[Message] = []
        self._log_file: Path | None = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _init_log_file(self) -> Path | None:
        if self.log_dir is None:
            return None
        self.log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return self.log_dir / f"web-agent_{timestamp}.json"

    @staticmethod
    def _save_trajectory(log_file: Path | None, messages: list[Message]) -> None:
        if log_file is None:
            return
        trajectory = [m.to_dict() for m in messages]
        with open(log_file, "w") as f:
            json.dump(trajectory, f, ensure_ascii=False, indent=2)

    def _make_tool_messages(self, tc_id: str, output: str) -> list[Message]:
        """Convert a tool call output into one or two Messages.

        For normal (non-screenshot) output a single ``Message.tool`` is returned.
        For screenshot output:
        - A multimodal ``Message.tool`` with text + image content blocks.
        - For OpenAI LLMs, an additional ``Message.user`` carrying the image so
          the model can see it (OpenAI tool messages are text-only).
        """
        if not output.startswith(SCREENSHOT_MARKER):
            return [Message.tool(tc_id, output)]

        b64 = output[len(SCREENSHOT_MARKER) :]
        image_block = {"type": "image", "image": {"url": f"data:image/png;base64,{b64}"}}
        content: list = [{"type": "text", "text": "Screenshot captured."}, image_block]
        messages: list[Message] = [Message.tool(tc_id, content)]

        if self._extra_image_as_user:
            messages.append(Message.user([image_block]))

        return messages

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self, task: str | list) -> str:
        """Run the web verification agent on the given task description.

        Args:
            task: Plain-text or multimodal task (problem statement to verify).

        Returns:
            The final LLM response (verdict string).
        """
        self._messages = []
        self._log_file = self._init_log_file()

        if self.system_prompt:
            self._messages.append(Message.system(self.system_prompt))
        self._messages.append(Message.user(task))

        for step in range(self.max_steps):
            logger.info("[WebAgent] Step %d/%d", step + 1, self.max_steps)
            response = self.llm.chat(self._messages, self.tool_list)
            self._messages.append(response)

            if not response.tool_calls:
                self._save_trajectory(self._log_file, self._messages)
                return response.content or ""

            extra_messages: list[Message] = []
            for tc in response.tool_calls:
                tool = self.tools.get(tc.name)
                if tool is None:
                    output = f"[error: unknown tool '{tc.name}']"
                    self._messages.append(Message.tool(tc.id, output))
                else:
                    logger.info("[WebAgent] Calling tool %s(%s)", tc.name, tc.arguments)
                    try:
                        output = tool.execute(**tc.arguments)
                    except Exception as exc:
                        output = f"[error: {exc}]"
                    msgs = self._make_tool_messages(tc.id, output)
                    self._messages.append(msgs[0])
                    extra_messages.extend(msgs[1:])
            # Append extra messages (e.g. user image blocks for OpenAI) only after
            # all tool results are in place, so the tool result block stays consecutive.
            self._messages.extend(extra_messages)

            self._save_trajectory(self._log_file, self._messages)

        return self._messages[-1].content or "[max steps reached]"
