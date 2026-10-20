from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from argus.data.content import Content
from argus.data.message import (
    AnyMessage,
    AssistantMessage,
    SystemMessage,
    ToolMessage,
    ToolResult,
    UserMessage,
)
from argus.llm.base import LLMClient
from argus.tools.browser import BrowserTool

logger = logging.getLogger(__name__)


class WebAgent:
    """A browser-controlling agent that verifies issue reproductions via screenshots.

    When a tool call returns a ``Content`` with images, the images are passed
    through to the LLM via ``ToolMessage``.  For OpenAI-based LLMs (which cannot
    carry images inside tool result messages) an additional ``UserMessage``
    carrying the images is appended so the model can still see the screenshot.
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
        self._messages: list[AnyMessage] = []
        self._log_file: Path | None = None
        self._last_screenshot: str | None = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _init_log_file(self) -> Path | None:
        if self.log_dir is None:
            return None
        self.log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return self.log_dir / f"web-agent_{timestamp}.json"

    def _save_trajectory(self, log_file: Path | None) -> None:
        if log_file is None:
            return
        with open(log_file, "w") as f:
            json.dump([asdict(m) for m in self._messages], f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run_with_screenshot(self, task: Content) -> tuple[str, str | None]:
        """Run the agent and return ``(text, last_screenshot_b64_or_None)``."""
        text = self.run(task)
        return text, self._last_screenshot

    def run(self, task: Content) -> str:
        """Run the web verification agent on the given task.

        Args:
            task: A ``Content`` object describing the task.

        Returns:
            The final LLM response text.
        """
        self._last_screenshot = None
        self._messages = []
        self._log_file = self._init_log_file()

        interaction_rules = (
            "Browser actions return an observed screenshot automatically. "
            "Inspect that observation before choosing the next action. Issue at most one "
            "action per turn. Use the latest observation_id when interacting. "
            "A stable image does not prove task success; a wait timeout means the page may "
            "still be changing. Take another screenshot when evidence is insufficient."
        )
        self._messages.append(
            SystemMessage(content=f"{self.system_prompt}\n\n{interaction_rules}".strip())
        )

        self._messages.append(UserMessage(content=task))

        for step in range(self.max_steps):
            logger.info("[WebAgent] Step %d/%d", step + 1, self.max_steps)
            response = self.llm.chat(self._messages, self.tool_list)
            self._messages.append(response)

            if not response.tool_calls:
                self._save_trajectory(self._log_file)
                return response.content or ""

            changed_page = False
            for tc in response.tool_calls:
                tool = self.tools.get(tc.name)
                changes_page = (
                    tc.name == self.browser.name
                    and tc.arguments.get("action") in BrowserTool.STATE_CHANGING_ACTIONS
                )
                if changes_page and changed_page:
                    output = Content(
                        text="[skipped: only one page-changing action is allowed per turn; "
                        "inspect the returned observation and choose your next action]"
                    )
                elif tool is None:
                    output = Content(text=f"[error: unknown tool '{tc.name}']")
                else:
                    logger.info("[WebAgent] Calling tool %s(%s)", tc.name, tc.arguments)
                    if changes_page:
                        changed_page = True
                    try:
                        output = tool.execute(**tc.arguments)
                    except Exception as exc:
                        output = Content(text=f"[error: {exc}]")
                if output.images:
                    self._last_screenshot = output.images[-1]
                self._messages.append(
                    ToolMessage(tool_result=ToolResult(tool_call_id=tc.id, content=output))
                )
            self._save_trajectory(self._log_file)

        last = self._messages[-1]
        return last.content if isinstance(last, AssistantMessage) else "[max steps reached]"
