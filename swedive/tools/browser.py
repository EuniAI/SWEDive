from __future__ import annotations

import asyncio
import base64
import json
from copy import deepcopy
from typing import Any, ClassVar

from swedive.data.content import Content
from swedive.tools.base import Tool


class BrowserTool(Tool):
    """Control a headless Chromium browser via Playwright.

    Coordinates are viewport-relative CSS pixels. Page-changing actions return
    a screenshot after a bounded visual stability check. Stability is a visual
    heuristic, not proof that application work has completed.
    """

    STATE_CHANGING_ACTIONS = frozenset(
        {
            "navigate",
            "click",
            "dblclick",
            "hover",
            "drag_and_drop",
            "type",
            "press",
            "scroll",
            "reload",
        }
    )

    name = "browser"
    description = (
        "Control a web browser. Supported actions: "
        "navigate, screenshot, click, dblclick, hover, drag_and_drop, type, press, scroll, "
        "reload, get_text, get_console_logs. Page-changing actions automatically return a screenshot "
        "with observation_id, URL, viewport and wait status. Inspect it before the next action; "
        "issue at most one page-changing action per turn. Pass its observation_id with the next "
        "interaction to reject coordinates based on an older observation."
    )
    parameters: ClassVar[dict[str, Any]] = {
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
                ],
                "description": (
                    "The browser action to perform. "
                    "To locate elements before clicking or typing: take a screenshot with "
                    "grid=true to overlay a coordinate grid, read the red x/y labels to estimate "
                    "the pixel position of the target element, then pass those coordinates to "
                    "click/type/hover."
                ),
            },
            "observation_id": {
                "type": "string",
                "description": "Optional latest observation ID used to choose this action. "
                "Stale IDs are rejected before execution.",
            },
            "url": {
                "type": "string",
                "description": "Required for navigate. URL to navigate to. Do NOT include for any other action.",
            },
            "grid": {
                "type": "boolean",
                "description": (
                    "Only for screenshot. Overlay a coordinate grid to identify x/y coordinates. "
                    "Do NOT include for any other action."
                ),
            },
            "grid_spacing": {
                "type": "integer",
                "description": "Only for screenshot with grid=true. Grid spacing in pixels (default 100). Do NOT include for any other action.",
            },
            "x": {
                "type": "number",
                "description": (
                    "Absolute x coordinate in pixels. "
                    "Required for: click, dblclick, hover, type, drag_and_drop. "
                    "Do NOT include for navigate, screenshot, press, scroll, reload, get_text, get_console_logs."
                ),
            },
            "y": {
                "type": "number",
                "description": (
                    "Absolute y coordinate in pixels. "
                    "Required for: click, dblclick, hover, type, drag_and_drop. "
                    "Do NOT include for navigate, screenshot, press, scroll, reload, get_text, get_console_logs."
                ),
            },
            "target_x": {
                "type": "number",
                "description": "Only for drag_and_drop. Destination x coordinate in pixels. Do NOT include for any other action.",
            },
            "target_y": {
                "type": "number",
                "description": "Only for drag_and_drop. Destination y coordinate in pixels. Do NOT include for any other action.",
            },
            "text": {
                "type": "string",
                "description": "Only for type. Text to type at the given x/y position. Do NOT include for any other action.",
            },
            "key": {
                "type": "string",
                "description": (
                    "Only for press. Key or key combination, e.g. 'Enter', 'ArrowDown', 'Control+a'. "
                    "Do NOT include for any other action."
                ),
            },
            "delta_x": {
                "type": "number",
                "description": "Only for scroll. Horizontal scroll delta in pixels. Do NOT include for any other action.",
            },
            "delta_y": {
                "type": "number",
                "description": "Only for scroll. Vertical scroll delta in pixels. Do NOT include for any other action.",
            },
        },
        "required": ["action"],
    }

    def __init__(
        self,
        headless: bool = True,
        settle_timeout: float = 2.0,
        stable_for: float = 0.3,
        enable_grid: bool = True,
    ) -> None:
        from playwright.async_api import async_playwright

        if not 0 < stable_for <= settle_timeout:
            raise ValueError("Require 0 < stable_for <= settle_timeout")
        self.enable_grid = enable_grid
        self.parameters = deepcopy(type(self).parameters)
        if not enable_grid:
            properties = self.parameters["properties"]
            del properties["grid"]
            del properties["grid_spacing"]
            properties["action"]["description"] = (
                "The browser action to perform. "
                "To locate elements before clicking or typing: inspect the screenshot and its "
                "viewport dimensions to estimate the pixel position of the target element, "
                "then pass those coordinates to click/type/hover."
            )
        self.settle_timeout = settle_timeout
        self.stable_for = stable_for
        self._observation_count = 0
        self._observation_id: str | None = None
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

    def _label_observation(self, output: Content, wait_status: str) -> Content:
        self._observation_count += 1
        self._observation_id = f"obs_{self._observation_count}"
        metadata = {
            "observation_id": self._observation_id,
            "url": self._page.url,
            "viewport": self._page.viewport_size,
            "wait_status": wait_status,
        }
        return Content(
            text=f"{output.text}\nObservation: {json.dumps(metadata)}", images=output.images
        )

    async def _observe(self, action_text: str) -> Content:
        """Wait for unchanged pixels, retaining the latest frame on timeout."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.settle_timeout
        previous: bytes | None = None
        unchanged_since = loop.time()
        status = "timeout"
        while loop.time() < deadline:
            remaining = deadline - loop.time()
            try:
                frame = await asyncio.wait_for(
                    self._page.screenshot(full_page=False, timeout=max(1, remaining * 1000)),
                    timeout=remaining,
                )
            except Exception:  # noqa: BLE001
                # Navigation may destroy the execution context while observing.
                # Retry within the same budget and keep any frame already captured.
                await asyncio.sleep(min(0.1, max(0, deadline - loop.time())))
                continue
            now = loop.time()
            if frame != previous:
                unchanged_since = now
            elif now - unchanged_since >= self.stable_for:
                previous = frame
                status = "stable"
                break
            previous = frame
            await asyncio.sleep(min(0.1, max(0, deadline - loop.time())))
        if previous is None:
            return Content(
                text=f"{action_text}\nObservation unavailable: screenshot capture failed within "
                "the wait budget. The action may have taken effect; observe before retrying."
            )
        return self._label_observation(
            Content(text=action_text, images=[base64.b64encode(previous).decode()]), status
        )

    async def _execute_async(self, action: str, **kwargs: Any) -> Content:
        observation_id = kwargs.pop("observation_id", None)
        if observation_id is not None and observation_id != self._observation_id:
            return Content(
                text="[error: stale observation_id; take a fresh screenshot before acting]"
            )
        try:
            output = await self._perform_action(action, **kwargs)
        except Exception as exc:
            if action not in self.STATE_CHANGING_ACTIONS:
                raise
            output = Content(text=f"[action error: {exc}; action may have partially completed]")
            self._observation_id = None
            return await self._observe(output.text)
        if action in self.STATE_CHANGING_ACTIONS and not output.text.startswith("[error:"):
            self._observation_id = None
            return await self._observe(output.text)
        if action == "screenshot" and output.images:
            return self._label_observation(output, "not_checked")
        return output

    async def _perform_action(self, action: str, **kwargs: Any) -> Content:
        if action == "navigate":
            url = kwargs.get("url", "")
            await self._page.goto(url, wait_until="domcontentloaded")
            return Content(text=f"Navigated to {url}")

        if action == "screenshot":
            grid = self.enable_grid and kwargs.get("grid", False)
            if grid:
                spacing = int(kwargs.get("grid_spacing", 100))
                await self._page.evaluate(f"""() => {{
                    let g = document.getElementById('__swedive_grid__');
                    if (g) g.remove();
                    g = document.createElement('canvas');
                    g.id = '__swedive_grid__';
                    const vw = window.innerWidth, vh = window.innerHeight;
                    g.width = vw; g.height = vh;
                    g.style.cssText = 'position:fixed;top:0;left:0;pointer-events:none;z-index:999998';
                    document.body.appendChild(g);
                    const ctx = g.getContext('2d');
                    ctx.strokeStyle = 'rgba(255,0,0,0.35)';
                    ctx.fillStyle = 'rgba(255,0,0,0.85)';
                    ctx.font = 'bold 10px monospace';
                    ctx.lineWidth = 0.5;
                    for (let x = 0; x <= vw; x += {spacing}) {{
                        ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, vh); ctx.stroke();
                        if (x > 0) ctx.fillText(x, x + 2, 10);
                    }}
                    for (let y = 0; y <= vh; y += {spacing}) {{
                        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(vw, y); ctx.stroke();
                        if (y > 0) ctx.fillText(y, 2, y - 2);
                    }}
                }}""")
            png_bytes = await self._page.screenshot(full_page=False)
            if grid:
                await self._page.evaluate(
                    "() => { const g = document.getElementById('__swedive_grid__'); if (g) g.remove(); }"
                )
            b64 = base64.b64encode(png_bytes).decode()
            vp = self._page.viewport_size or {"width": "?", "height": "?"}
            return Content(
                text=f"Screenshot captured. Viewport: {vp['width']}x{vp['height']}px. "
                f"Use these pixel dimensions to estimate x/y coordinates from the image.",
                images=[b64],
            )

        if action == "click":
            x, y = kwargs.get("x"), kwargs.get("y")
            if x is None or y is None:
                return Content(text="[error: click requires 'x' and 'y']")
            await self._page.mouse.click(x, y)
            return Content(text=f"Clicked at ({x}, {y})")

        if action == "dblclick":
            x, y = kwargs.get("x"), kwargs.get("y")
            if x is None or y is None:
                return Content(text="[error: dblclick requires 'x' and 'y']")
            await self._page.mouse.dblclick(x, y)
            return Content(text=f"Double-clicked at ({x}, {y})")

        if action == "hover":
            x, y = kwargs.get("x"), kwargs.get("y")
            if x is None or y is None:
                return Content(text="[error: hover requires 'x' and 'y']")
            await self._page.mouse.move(x, y)
            return Content(text=f"Hovered at ({x}, {y})")

        if action == "drag_and_drop":
            x, y = kwargs.get("x"), kwargs.get("y")
            target_x, target_y = kwargs.get("target_x"), kwargs.get("target_y")
            if x is None or y is None or target_x is None or target_y is None:
                return Content(
                    text="[error: drag_and_drop requires 'x', 'y', 'target_x', 'target_y']"
                )
            await self._page.mouse.move(x, y)
            await self._page.mouse.down()
            await self._page.mouse.move(target_x, target_y)
            await self._page.mouse.up()
            return Content(text=f"Dragged from ({x}, {y}) to ({target_x}, {target_y})")

        if action == "type":
            x, y = kwargs.get("x"), kwargs.get("y")
            text = kwargs.get("text", "")
            if x is None or y is None:
                return Content(text="[error: type requires 'x' and 'y' to focus the element]")
            await self._page.mouse.click(x, y)
            await self._page.keyboard.type(text)
            return Content(text=f"Typed {text!r} at ({x}, {y})")

        if action == "press":
            key = kwargs.get("key", "")
            if not key:
                return Content(text="[error: press requires 'key']")
            await self._page.keyboard.press(key)
            return Content(text=f"Pressed '{key}'")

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
        if hasattr(self, "_loop"):
            self.cleanup()
