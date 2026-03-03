from __future__ import annotations

import asyncio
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
        from playwright.async_api import async_playwright

        self._loop = asyncio.new_event_loop()
        self._console_logs: list[str] = []

        async def _init() -> None:
            self._pw_ctx = async_playwright()
            self._playwright = await self._pw_ctx.__aenter__()
            self._browser = await self._playwright.chromium.launch(headless=headless)
            self._page = await self._browser.new_page()
            self._page.on(
                "console", lambda msg: self._console_logs.append(f"[{msg.type}] {msg.text}")
            )
            self._page.on("pageerror", lambda err: self._console_logs.append(f"[pageerror] {err}"))

        self._loop.run_until_complete(_init())

    def execute(self, action: str, **kwargs: Any) -> str:  # type: ignore[override]
        return self._loop.run_until_complete(self._execute_async(action, **kwargs))

    async def _execute_async(self, action: str, **kwargs: Any) -> str:
        if action == "navigate":
            url = kwargs.get("url", "")
            await self._page.goto(url, wait_until="domcontentloaded")
            return f"Navigated to {url}"

        if action == "screenshot":
            png_bytes = await self._page.screenshot(full_page=False)
            b64 = base64.b64encode(png_bytes).decode()
            return f"{SCREENSHOT_MARKER}{b64}"

        if action == "click":
            selector = kwargs.get("selector", "")
            await self._page.click(selector)
            return f"Clicked '{selector}'"

        if action == "type":
            selector = kwargs.get("selector", "")
            text = kwargs.get("text", "")
            await self._page.fill(selector, text)
            return f"Typed into '{selector}'"

        if action == "scroll":
            delta_x = kwargs.get("delta_x", 0)
            delta_y = kwargs.get("delta_y", 0)
            await self._page.mouse.wheel(delta_x, delta_y)
            return f"Scrolled ({delta_x}, {delta_y})"

        if action == "get_text":
            return await self._page.inner_text("body")

        if action == "get_console_logs":
            if not self._console_logs:
                return "No console output."
            logs = "\n".join(self._console_logs)
            self._console_logs.clear()
            return logs

        return f"[error: unknown action '{action}']"

    def cleanup(self) -> None:
        """Close the browser and stop the Playwright process."""

        async def _cleanup() -> None:
            await self._browser.close()
            await self._pw_ctx.__aexit__(None, None, None)

        try:
            if not self._loop.is_closed():
                self._loop.run_until_complete(_cleanup())
        finally:
            if not self._loop.is_closed():
                self._loop.close()

    def __del__(self) -> None:
        self.cleanup()
