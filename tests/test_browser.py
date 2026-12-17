from __future__ import annotations

import asyncio
import base64
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from swedive.tools.browser import BrowserTool


@pytest.fixture
def browser():
    tool = BrowserTool.__new__(BrowserTool)
    tool.enable_grid = True
    tool.settle_timeout = 0.04
    tool.stable_for = 0.005
    tool._observation_count = 0
    tool._observation_id = None
    tool._console_logs = []
    tool._page = SimpleNamespace(
        url="http://localhost/example",
        viewport_size={"width": 1280, "height": 720},
        screenshot=AsyncMock(return_value=b"frame"),
        evaluate=AsyncMock(),
        goto=AsyncMock(),
        reload=AsyncMock(),
        mouse=SimpleNamespace(
            **{name: AsyncMock() for name in ("click", "dblclick", "move", "down", "up", "wheel")}
        ),
        keyboard=SimpleNamespace(type=AsyncMock(), press=AsyncMock()),
        inner_text=AsyncMock(return_value="page text"),
    )
    return tool


def test_grid_schema_is_isolated_per_browser(monkeypatch):
    page = MagicMock()
    chromium = SimpleNamespace(new_page=AsyncMock(return_value=page))
    playwright = SimpleNamespace(chromium=SimpleNamespace(launch=AsyncMock(return_value=chromium)))
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=playwright)
    module = SimpleNamespace(async_playwright=lambda: context)
    monkeypatch.setitem(sys.modules, "playwright.async_api", module)

    no_grid = BrowserTool(enable_grid=False)
    baseline = BrowserTool()
    try:
        assert no_grid.enable_grid is False
        assert "grid" not in no_grid.parameters["properties"]
        assert "grid_spacing" not in no_grid.parameters["properties"]
        assert "grid" not in no_grid.parameters["properties"]["action"]["description"]
        assert "viewport dimensions" in no_grid.parameters["properties"]["action"]["description"]
        assert baseline.enable_grid is True
        assert baseline.parameters == BrowserTool.parameters
        assert "grid" in baseline.parameters["properties"]
        assert "grid_spacing" in baseline.parameters["properties"]
        baseline.parameters["properties"]["action"]["description"] = "changed"
        assert BrowserTool.parameters["properties"]["action"]["description"] != "changed"
    finally:
        no_grid._loop.close()
        baseline._loop.close()


@pytest.mark.parametrize("requested", [False, True])
def test_disabled_grid_returns_plain_screenshot_even_when_requested(browser, requested):
    browser.enable_grid = False
    output = asyncio.run(browser._execute_async("screenshot", grid=requested, grid_spacing=50))
    assert output.images == [base64.b64encode(b"frame").decode()]
    assert metadata(output)["observation_id"] == "obs_1"
    browser._page.evaluate.assert_not_awaited()
    browser._page.screenshot.assert_awaited_once_with(full_page=False)


def test_enabled_grid_still_adds_and_removes_overlay(browser):
    output = asyncio.run(browser._execute_async("screenshot", grid=True, grid_spacing=50))
    assert output.images == [base64.b64encode(b"frame").decode()]
    assert browser._page.evaluate.await_count == 2
    assert "document.createElement('canvas')" in browser._page.evaluate.await_args_list[0].args[0]
    assert "x += 50" in browser._page.evaluate.await_args_list[0].args[0]
    assert "g.remove()" in browser._page.evaluate.await_args_list[1].args[0]


def metadata(content):
    return json.loads(content.text.split("Observation: ")[1])


@pytest.mark.parametrize(
    "action,arguments",
    [
        ("navigate", {"url": "http://localhost/example"}),
        ("reload", {}),
        ("click", {"x": 1, "y": 2}),
        ("dblclick", {"x": 1, "y": 2}),
        ("hover", {"x": 1, "y": 2}),
        ("drag_and_drop", {"x": 1, "y": 2, "target_x": 3, "target_y": 4}),
        ("type", {"x": 1, "y": 2, "text": "hello"}),
        ("press", {"key": "Enter"}),
        ("scroll", {"delta_y": 100}),
    ],
)
def test_page_actions_return_observation(browser, action, arguments):
    output = asyncio.run(browser._execute_async(action, **arguments))
    assert output.images == [base64.b64encode(b"frame").decode()]
    observation = metadata(output)
    assert observation["observation_id"] == "obs_1"
    assert observation["url"] == browser._page.url
    assert observation["viewport"] == {"width": 1280, "height": 720}


def test_wait_detects_stable_frames(browser):
    browser.settle_timeout = 0.5
    output = asyncio.run(browser._execute_async("click", x=1, y=2))
    assert metadata(output)["wait_status"] == "stable"
    assert browser._page.screenshot.await_count >= 2


def test_changing_page_returns_latest_frame_on_timeout(browser):
    browser.settle_timeout = 0.15
    frames = []

    async def screenshot(**kwargs):
        frame = f"frame-{len(frames)}".encode()
        frames.append(frame)
        return frame

    browser._page.screenshot.side_effect = screenshot
    output = asyncio.run(browser._execute_async("scroll", delta_y=100))
    assert metadata(output)["wait_status"] == "timeout"
    assert output.images == [base64.b64encode(frames[-1]).decode()]


def test_stalled_capture_is_bounded_and_invalidates_old_observation(browser):
    async def screenshot(**kwargs):
        await asyncio.sleep(10)

    browser._page.screenshot.side_effect = screenshot
    browser._observation_id = "obs_1"
    output = asyncio.run(browser._execute_async("click", x=1, y=2))
    assert not output.images
    assert "Observation unavailable" in output.text
    assert browser._observation_id is None
    browser._page.mouse.click.assert_awaited_once()


def test_action_exception_still_observes_without_retrying_action(browser):
    browser._page.mouse.click.side_effect = RuntimeError("navigation interrupted")
    output = asyncio.run(browser._execute_async("click", x=1, y=2))
    assert "action error" in output.text
    assert output.images
    browser._page.mouse.click.assert_awaited_once()


def test_stale_observation_rejected_before_action(browser):
    browser._observation_id = "obs_2"
    output = asyncio.run(browser._execute_async("click", x=1, y=2, observation_id="obs_1"))
    assert "stale observation_id" in output.text
    browser._page.mouse.click.assert_not_awaited()
    browser._page.screenshot.assert_not_awaited()


def test_explicit_screenshot_labels_and_advances_observation(browser):
    first = asyncio.run(browser._execute_async("screenshot"))
    second = asyncio.run(browser._execute_async("screenshot", observation_id="obs_1"))
    assert metadata(first)["observation_id"] == "obs_1"
    assert metadata(second)["observation_id"] == "obs_2"
    assert metadata(second)["wait_status"] == "not_checked"


def test_read_only_and_invalid_actions_do_not_capture(browser):
    output = asyncio.run(browser._execute_async("get_text"))
    assert output.text == "page text"
    error = asyncio.run(browser._execute_async("click"))
    assert "requires" in error.text
    browser._page.screenshot.assert_not_awaited()
