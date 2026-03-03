from __future__ import annotations

import base64
from typing import Any

from argus.tools.base import Tool

SCREENSHOT_MARKER = "SCREENSHOT_PNG_BASE64:"


class BrowserTool(Tool):
    """Control a headless Chromium browser via Playwright.

    Supports navigate, screenshot, click, type, scroll, and get_text actions.
    The ``screenshot`` action returns a ``SCREENSHOT_PNG_BASE64:<b64>`` string
    that callers (e.g. WebAgent) can detect and convert to a multimodal message.
    """

    name = "browser"
    description = "Control a web browser. Supported actions: navigate, screenshot, click, type, scroll, get_text, get_console_logs."
    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "navigate",
                    "screenshot",
                    "click",
                    "type",
                    "scroll",
                    "get_text",
                    "get_console_logs",
                ],
                "description": "The browser action to perform.",
            },
            "url": {"type": "string", "description": "URL to navigate to (navigate action)."},
            "selector": {
                "type": "string",
                "description": "CSS selector for the target element (click, type actions).",
            },
            "text": {
                "type": "string",
                "description": "Text to enter into the element (type action).",
            },
            "delta_x": {
                "type": "number",
                "description": "Horizontal scroll delta in pixels (scroll action).",
            },
            "delta_y": {
                "type": "number",
                "description": "Vertical scroll delta in pixels (scroll action).",
            },
        },
        "required": ["action"],
    }

    def __init__(self, headless: bool = True) -> None:
        from playwright.sync_api import sync_playwright

        self._playwright_ctx = sync_playwright()
        self._playwright = self._playwright_ctx.start()
        self._browser = self._playwright.chromium.launch(headless=headless)
        self._page = self._browser.new_page()
        self._console_logs: list[str] = []

        self._page.on("console", lambda msg: self._console_logs.append(f"[{msg.type}] {msg.text}"))
        self._page.on("pageerror", lambda err: self._console_logs.append(f"[pageerror] {err}"))

    def execute(self, action: str, **kwargs: Any) -> str:  # type: ignore[override]
        if action == "navigate":
            url = kwargs.get("url", "")
            self._page.goto(url, wait_until="domcontentloaded")
            return f"Navigated to {url}"

        if action == "screenshot":
            png_bytes = self._page.screenshot(full_page=False)
            b64 = base64.b64encode(png_bytes).decode()
            return f"{SCREENSHOT_MARKER}{b64}"

        if action == "click":
            selector = kwargs.get("selector", "")
            self._page.click(selector)
            return f"Clicked '{selector}'"

        if action == "type":
            selector = kwargs.get("selector", "")
            text = kwargs.get("text", "")
            self._page.fill(selector, text)
            return f"Typed into '{selector}'"

        if action == "scroll":
            delta_x = kwargs.get("delta_x", 0)
            delta_y = kwargs.get("delta_y", 0)
            self._page.mouse.wheel(delta_x, delta_y)
            return f"Scrolled ({delta_x}, {delta_y})"

        if action == "get_text":
            return self._page.inner_text("body")

        if action == "get_console_logs":
            if not self._console_logs:
                return "No console output."
            logs = "\n".join(self._console_logs)
            self._console_logs.clear()
            return logs

        return f"[error: unknown action '{action}']"

    def cleanup(self) -> None:
        """Close the browser and stop the Playwright process."""
        self._browser.close()
        self._playwright.stop()

    def __del__(self) -> None:
        self.cleanup()
