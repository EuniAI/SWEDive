from __future__ import annotations

from unittest.mock import MagicMock

from swedive.data.content import Content
from swedive.tools.ask_web_agent import AskWebAgentTool

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_tool(
    text: str = "page description", screenshot: str | None = "img_b64", max_calls: int = 5
):
    mock_web_agent = MagicMock()
    mock_web_agent.run_with_screenshot.return_value = (text, screenshot)
    return AskWebAgentTool(web_agent=mock_web_agent, max_calls=max_calls), mock_web_agent


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_normal_call_returns_content_with_text_and_screenshot():
    tool, _ = make_tool(text="Looks great", screenshot="base64screenshot")
    result = tool.execute(url="http://example.com")
    assert isinstance(result, Content)
    assert result.text == "Looks great"
    assert result.images == ["base64screenshot"]


def test_call_limit_enforcement():
    """After max_calls, returns an error Content and does NOT call the web agent."""
    tool, mock_web_agent = make_tool(max_calls=2)
    tool.execute(url="http://example.com")
    tool.execute(url="http://example.com")
    # Third call should be blocked
    result = tool.execute(url="http://example.com")
    assert isinstance(result, Content)
    assert "limit" in result.text.lower() or "Call limit" in result.text
    assert mock_web_agent.run_with_screenshot.call_count == 2


def test_question_is_appended_to_task_prompt():
    """The question parameter should appear in the task passed to the web agent."""
    tool, mock_web_agent = make_tool()
    tool.execute(url="http://example.com", question="Does the chart render correctly?")
    call_args = mock_web_agent.run_with_screenshot.call_args
    task_content: Content = call_args[0][0]
    assert "Does the chart render correctly?" in task_content.text


def test_no_screenshot_images_list_is_empty():
    """When the web agent returns None as screenshot, images list should be empty."""
    tool, _ = make_tool(text="Nothing to see", screenshot=None)
    result = tool.execute(url="http://example.com")
    assert isinstance(result, Content)
    assert result.images == []


def test_call_count_increments_correctly():
    tool, mock_web_agent = make_tool(max_calls=3)
    assert tool._call_count == 0
    tool.execute(url="http://a.com")
    assert tool._call_count == 1
    tool.execute(url="http://b.com")
    assert tool._call_count == 2
    # Third call: still within limit
    tool.execute(url="http://c.com")
    assert tool._call_count == 3
    # Fourth call: blocked, count should NOT increment
    tool.execute(url="http://d.com")
    assert tool._call_count == 3
    assert mock_web_agent.run_with_screenshot.call_count == 3
