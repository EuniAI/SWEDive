from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from swedive.data.content import Content
from swedive.data.verification import VerificationResult
from swedive.tools.base import Tool

if TYPE_CHECKING:
    from swedive.web_agent import WebAgent


class AskWebAgentTool(Tool):
    """Let the code agent delegate visual verification to the web agent.

    The code agent calls this tool with a URL (and an optional question) to ask
    the web agent to navigate there, take a screenshot, and return a description
    of what it observes along with the screenshot image.  This creates a
    real-time feedback loop: the code agent can check whether its server is
    rendering correctly *while* it is still running.
    """

    name = "ask_web_agent"
    description = (
        "Ask the web-browsing agent to solve a task by navigating to a URL and describing what it sees. "
        "Use this to verify that a page or server is working as expected. "
        "Returns JSON with status (pass/fail/inconclusive), reason, summary, checks and evidence_ids, plus the cited current screenshot when available. Treat inconclusive as unverified, not success. "
        "IMPORTANT: you may call this tool at most 10 times in total — use these calls wisely (e.g. only after the server is confirmed up, and after each meaningful fix)."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "The URL the web agent should navigate to.",
            },
            "question": {
                "type": "string",
                "description": (
                    "Optional. What to look for or verify on the page. "
                    "E.g. 'Does the chart render correctly?' or "
                    "'Is the layout broken on mobile?'"
                ),
            },
        },
        "required": ["url"],
    }

    def __init__(self, web_agent: WebAgent, max_calls: int = 10) -> None:
        self._web_agent = web_agent
        self._max_calls = max_calls
        self._call_count = 0

    def execute(self, url: str, question: str = "", **_: Any) -> Content:  # type: ignore[override]
        if self._call_count >= self._max_calls:
            return Content(
                text=VerificationResult(
                    status="inconclusive",
                    reason="call_limit_reached",
                    summary=f"Web agent call limit reached ({self._call_count}/{self._max_calls}).",
                ).to_json()
            )
        self._call_count += 1
        task = ""
        if question:
            task += f"QUESTION TO ANSWER: {question}\n\n"
        task += f"URL: {url}\n\n"
        task += (
            "Steps:\n"
            "1. Navigate to the URL and inspect the automatically returned screenshot.\n"
            "2. If the page is blank or shows errors, get console logs and report the exact error messages.\n"
            "3. If the question requires interaction (clicking buttons, typing values, scrolling), perform one action per turn and inspect its returned screenshot before continuing.\n"
            "4. Use get_text to read specific values if visual inspection is not precise enough.\n"
            "5. Return the required verdict JSON with concrete checks and observed evidence_ids. Use inconclusive when evidence is insufficient or navigation fails."
        )
        text, screenshot = self._web_agent.run_with_screenshot(Content(text=task))
        return Content(text=text, images=[screenshot] if screenshot else [])
