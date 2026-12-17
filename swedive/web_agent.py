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
from swedive.data.verification import VerificationResult
from swedive.llm.base import LLMClient
from swedive.tools.browser import BrowserTool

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
        enable_grid: bool = True,
    ) -> None:
        self.llm = llm
        self.browser = BrowserTool(headless=headless, enable_grid=enable_grid)
        self.tools = {self.browser.name: self.browser}
        self.tool_list = [self.browser]
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self._messages: list[AnyMessage] = []
        self._log_file: Path | None = None
        self._last_screenshot: str | None = None
        self._evidence: set[str] = set()
        self._latest_observation: str | None = None
        self._navigation_failed = False
        self.last_result: VerificationResult | None = None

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

    def _record_observation(self, output: Content) -> None:
        if not output.images:
            return
        # Only called for BrowserTool observations, never arbitrary page text.
        try:
            metadata = json.loads(output.text.rsplit("\nObservation: ", 1)[1])
            observation_id = metadata["observation_id"]
        except (ValueError, IndexError, KeyError, TypeError):
            return
        if not isinstance(observation_id, str) or not observation_id:
            return
        self._evidence.add(observation_id)
        self._latest_observation = observation_id
        self._last_screenshot = output.images[-1]

    def _validate_completion(self, text: str) -> VerificationResult:
        result = VerificationResult.from_completion(text)
        if any(item not in self._evidence for item in result.evidence_ids):
            raise ValueError("evidence_ids must reference screenshots observed in this run")
        if result.status != "inconclusive":
            if self._navigation_failed:
                raise ValueError("Navigation failed; recover navigation or return inconclusive")
            if not self._latest_observation or self._latest_observation not in result.evidence_ids:
                raise ValueError(
                    "Cite the latest screenshot after the last page action; "
                    "take a screenshot if no current observation is available"
                )
        elif self._navigation_failed:
            result.reason = "navigation_failed"
        return result

    def _finish(self, result: VerificationResult) -> str:
        self.last_result = result
        # Never attach an older or uncited image to the final verdict.
        if self._latest_observation not in result.evidence_ids:
            self._last_screenshot = None
        text = result.to_json()
        self._messages.append(AssistantMessage(content=text))
        self._save_trajectory(self._log_file)
        return text

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run_with_screenshot(self, task: Content) -> tuple[str, str | None]:
        """Return (validated verdict JSON, cited current screenshot or None)."""
        text = self.run(task)
        return text, self._last_screenshot

    def run(self, task: Content) -> str:
        """Run the web verification agent on the given task.

        Args:
            task: A ``Content`` object describing the task.

        Returns:
            Validated JSON with status, reason, summary, checks, and evidence_ids.
        """
        self._last_screenshot = None
        self._evidence = set()
        self._latest_observation = None
        self._navigation_failed = False
        self.last_result = None
        self._messages = []
        self._log_file = self._init_log_file()

        interaction_rules = (
            "Browser actions return an observed screenshot automatically. "
            "Inspect that observation before choosing the next action. Issue at most one "
            "action per turn. Use the latest observation_id when interacting. "
            "A stable image does not prove task success; a wait timeout means the page may "
            "still be changing. Take another screenshot when evidence is insufficient. "
            'When finished, return ONLY a JSON object: {"status":"pass|fail|inconclusive", '
            '"summary":"answer and limitations", "checks":[{"expected":"expected behavior", '
            '"observed":"actual evidence", "passed":true}], "evidence_ids":["obs_1"]}. '
            "For pass/fail, include concrete checks and cite the latest screenshot after the "
            "last page action. All cited IDs must come from this run. Use fail only for an "
            "observed unmet requirement. Use inconclusive for navigation failures or insufficient "
            "evidence (checks and evidence_ids may be empty). Never infer task success solely "
            "from successful tool execution or visual stability."
        )
        self._messages.append(
            SystemMessage(content=f"{self.system_prompt}\n\n{interaction_rules}".strip())
        )

        self._messages.append(UserMessage(content=task))

        completion_error = ""
        for step in range(self.max_steps):
            logger.info("[WebAgent] Step %d/%d", step + 1, self.max_steps)
            try:
                response = self.llm.chat(self._messages, self.tool_list)
            except Exception as exc:  # noqa: BLE001
                return self._finish(
                    VerificationResult(
                        status="inconclusive",
                        reason="llm_error",
                        summary=f"Model call failed: {exc}",
                    )
                )
            self._messages.append(response)

            if not response.tool_calls:
                try:
                    result = self._validate_completion(response.content or "")
                except ValueError as exc:
                    completion_error = str(exc)
                    self._messages.append(
                        UserMessage(
                            content=Content(
                                text=f"Completion rejected: {exc}. Obtain missing evidence or correct the "
                                "JSON. If verification is not possible, return inconclusive."
                            )
                        )
                    )
                    self._save_trajectory(self._log_file)
                    continue
                return self._finish(result)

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
                        # Conservatively invalidate even if the action subsequently raises.
                        self._latest_observation = None
                        self._last_screenshot = None
                    try:
                        output = tool.execute(**tc.arguments)
                    except Exception as exc:  # noqa: BLE001
                        output = Content(text=f"[error: {exc}]")
                    if tc.name == self.browser.name:
                        if tc.arguments.get("action") in ("navigate", "reload"):
                            self._navigation_failed = output.text.startswith(
                                ("[error:", "[action error:")
                            )
                        self._record_observation(output)
                self._messages.append(
                    ToolMessage(tool_result=ToolResult(tool_call_id=tc.id, content=output))
                )
            self._save_trajectory(self._log_file)

        return self._finish(
            VerificationResult(
                status="inconclusive",
                reason="max_steps_reached",
                summary="Step budget exhausted without a validated verdict. " + completion_error,
                evidence_ids=[self._latest_observation] if self._latest_observation else [],
            )
        )
