from __future__ import annotations

import asyncio
import base64
from typing import Any

from argus.data.content import Content
from argus.tools.base import Tool


class BrowserTool(Tool):
    """Control a headless Chromium browser via Playwright.

    Supports navigate, screenshot, click, dblclick, hover, drag_and_drop,
    type, press, scroll, reload, get_text, and get_console_logs actions.
    For ``hover`` and ``click``, pass ``x``/``y`` pixel coordinates to target
    canvas elements or precise positions; otherwise pass a CSS ``selector``.
    The ``screenshot`` action returns a ``Content`` object with the PNG image
    attached; all other actions return text-only ``Content``.
    """

    name = "browser"
    description = (
        "Control a web browser. Supported actions: "
        "navigate, screenshot, click, dblclick, hover, drag_and_drop, type, press, scroll, "
        "reload, get_text, get_console_logs."
    )
    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "navigate",
                    "screenshot",
                    "click",
                    "dblclick",
                    "hover",
                    "drag_and_drop",
                    "type",
                    "press",
                    "scroll",
                    "reload",
                    "get_text",
                    "get_console_logs",
                    "get_element_bounds",
                ],
                "description": (
                    "The browser action to perform. "
                    "Use get_element_bounds to get the pixel position and size of an element "
                    "(e.g. a canvas), then use those coordinates with hover or click."
                ),
            },
            "url": {"type": "string", "description": "URL to navigate to (navigate action)."},
            "selector": {
                "type": "string",
                "description": (
                    "CSS selector for the target element "
                    "(click, dblclick, hover, drag_and_drop source, type, press actions). "
                    "For hover and click, x/y coordinates take precedence over selector."
                ),
            },
            "x": {
                "type": "number",
                "description": (
                    "Absolute x coordinate in pixels for hover or click. "
                    "Use instead of selector for canvas elements or precise positions."
                ),
            },
            "y": {
                "type": "number",
                "description": (
                    "Absolute y coordinate in pixels for hover or click. "
                    "Use instead of selector for canvas elements or precise positions."
                ),
            },
            "target_selector": {
                "type": "string",
                "description": "CSS selector for the drop target element (drag_and_drop action).",
            },
            "text": {
                "type": "string",
                "description": "Text to enter into the element (type action).",
            },
            "key": {
                "type": "string",
                "description": (
                    "Key or key combination to press, e.g. 'Enter', 'ArrowDown', 'Control+a' "
                    "(press action). Uses Playwright key names."
                ),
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

    def execute(self, action: str, **kwargs: Any) -> Content:  # type: ignore[override]
        return self._loop.run_until_complete(self._execute_async(action, **kwargs))

    async def _execute_async(self, action: str, **kwargs: Any) -> Content:
        if action == "navigate":
            url = kwargs.get("url", "")
            await self._page.goto(url, wait_until="domcontentloaded")
            return Content(text=f"Navigated to {url}")

        if action == "screenshot":
            png_bytes = await self._page.screenshot(full_page=False)
            b64 = base64.b64encode(png_bytes).decode()
            return Content(text="Screenshot captured.", images=[b64])

        if action == "click":
            x, y = kwargs.get("x"), kwargs.get("y")
            if x is not None and y is not None:
                await self._page.mouse.click(x, y)
                return Content(text=f"Clicked at ({x}, {y})")
            selector = kwargs.get("selector", "")
            await self._page.click(selector)
            return Content(text=f"Clicked '{selector}'")

        if action == "dblclick":
            selector = kwargs.get("selector", "")
            await self._page.dblclick(selector)
            return Content(text=f"Double-clicked '{selector}'")

        if action == "hover":
            x, y = kwargs.get("x"), kwargs.get("y")
            if x is not None and y is not None:
                await self._page.mouse.move(x, y)
                return Content(text=f"Hovered at ({x}, {y})")
            selector = kwargs.get("selector", "")
            await self._page.hover(selector)
            return Content(text=f"Hovered over '{selector}'")

        if action == "drag_and_drop":
            selector = kwargs.get("selector", "")
            target_selector = kwargs.get("target_selector", "")
            await self._page.drag_and_drop(selector, target_selector)
            return Content(text=f"Dragged '{selector}' to '{target_selector}'")

        if action == "type":
            selector = kwargs.get("selector", "")
            text = kwargs.get("text", "")
            await self._page.fill(selector, text)
            return Content(text=f"Typed into '{selector}'")

        if action == "press":
            selector = kwargs.get("selector", "")
            key = kwargs.get("key", "")
            if selector:
                await self._page.press(selector, key)
            else:
                await self._page.keyboard.press(key)
            return Content(text=f"Pressed '{key}'" + (f" on '{selector}'" if selector else ""))

        if action == "scroll":
            delta_x = kwargs.get("delta_x", 0)
            delta_y = kwargs.get("delta_y", 0)
            await self._page.mouse.wheel(delta_x, delta_y)
            return Content(text=f"Scrolled ({delta_x}, {delta_y})")

        if action == "reload":
            await self._page.reload(wait_until="domcontentloaded")
            return Content(text="Page reloaded.")

        if action == "get_text":
            return Content(text=await self._page.inner_text("body"))

        if action == "get_element_bounds":
            selector = kwargs.get("selector", "")
            el = await self._page.query_selector(selector)
            if el is None:
                return Content(text=f"[error: element not found for selector '{selector}']")
            box = await el.bounding_box()
            if box is None:
                return Content(text=f"[error: element '{selector}' has no bounding box (hidden?)]")
            return Content(
                text=(
                    f"Element '{selector}' bounds: "
                    f"x={box['x']:.0f}, y={box['y']:.0f}, "
                    f"width={box['width']:.0f}, height={box['height']:.0f}. "
                    f"Center: ({box['x'] + box['width'] / 2:.0f}, {box['y'] + box['height'] / 2:.0f})"
                )
            )

        if action == "get_console_logs":
            if not self._console_logs:
                return Content(text="No console output.")
            logs = "\n".join(self._console_logs)
            self._console_logs.clear()
            return Content(text=logs)

        return Content(text=f"[error: unknown action '{action}']")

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
