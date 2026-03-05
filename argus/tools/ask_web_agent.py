from __future__ import annotations

from typing import TYPE_CHECKING, Any

from argus.tools.base import Tool

if TYPE_CHECKING:
    from argus.web_agent import WebAgent


class AskWebAgentTool(Tool):
    """Let the code agent delegate visual verification to the web agent.

    The code agent calls this tool with a URL (and an optional question) to ask
    the web agent to navigate there, take a screenshot, and return a plain-text
    description of what it observes.  This creates a real-time feedback loop:
    the code agent can check whether its server is rendering correctly *while*
    it is still running, rather than waiting for a post-hoc verification step.
    """

    name = "ask_web_agent"
    description = (
        "Ask the web-browsing agent to solve a task by navigating to a URL and describing what it sees. "
        "Use this to verify that a page or server is working as expected. "
        "Returns a plain-text description of the page appearance."
        "IMPORTANT: you may call this tool at most 5 times in total — use these calls wisely (e.g. only after the server is confirmed up, and after each meaningful fix)."
    )
    parameters = {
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

    def __init__(self, web_agent: WebAgent, max_calls: int = 5) -> None:
        self._web_agent = web_agent
        self._max_calls = max_calls
        self._call_count = 0

    def execute(self, url: str, question: str = "", **_: Any) -> str:  # type: ignore[override]
        if self._call_count >= self._max_calls:
            return (
                f"[ask_web_agent] Call limit reached ({self._max_calls}/{self._max_calls}). "
                "No more web agent calls are allowed. Use curl or inspect HTML to verify instead."
            )
        self._call_count += 1
        task = (
            f"Navigate to {url} and take a screenshot. "
            f"Describe in detail what you see on the page and answer the question."
            f"If the page appears to be blank or not rendering, check console logs and include any error messages in your description. "
        )
        if question:
            task += f" Pay special attention to: {question}"
        return self._web_agent.run(task)
