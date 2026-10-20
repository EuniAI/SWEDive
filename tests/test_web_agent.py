from __future__ import annotations

from unittest.mock import MagicMock, patch

from argus.data.content import Content
from argus.data.message import (
    AssistantMessage,
    ToolCall,
    ToolMessage,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_web_agent(llm_responses, tool_return_content=None):
    """
    Create a WebAgent with:
      - a mocked LLM whose chat() returns the given responses in order
      - a mocked BrowserTool whose execute() returns tool_return_content
    """
    from argus.web_agent import WebAgent

    mock_llm = MagicMock()
    mock_llm.chat.side_effect = list(llm_responses)

    mock_browser = MagicMock()
    mock_browser.name = "browser"
    if tool_return_content is not None:
        mock_browser.execute.return_value = tool_return_content

    with patch("argus.web_agent.BrowserTool", return_value=mock_browser):
        agent = WebAgent(llm=mock_llm, system_prompt="", max_steps=5)

    # Replace tools dict so our mock is found by name
    agent.tools = {"browser": mock_browser}
    agent.tool_list = [mock_browser]
    agent.llm = mock_llm
    return agent


# ---------------------------------------------------------------------------
# WebAgent.run() tests
# ---------------------------------------------------------------------------


def test_single_step_with_screenshot_returns_text_and_sets_last_screenshot():
    """LLM calls browser tool, tool returns screenshot, LLM returns final text."""
    screenshot_b64 = "screenshotdata"
    browser_content = Content(text="Page loaded", images=[screenshot_b64])

    tc = ToolCall(id="tc1", name="browser", arguments={"action": "screenshot"})
    step1 = AssistantMessage(content=None, tool_calls=[tc])
    step2 = AssistantMessage(content="Page looks good.", tool_calls=[])

    agent = make_web_agent([step1, step2], tool_return_content=browser_content)

    result = agent.run(Content(text="check this page"))
    assert result == "Page looks good."
    assert agent._last_screenshot == screenshot_b64


def test_max_steps_reached_returns_sentinel():
    """When max_steps exhausted and last message is a ToolMessage, return sentinel."""
    tc = ToolCall(id="tc1", name="browser", arguments={"action": "screenshot"})
    looping_response = AssistantMessage(content=None, tool_calls=[tc])
    browser_content = Content(text="output")

    mock_llm = MagicMock()
    mock_llm.chat.return_value = looping_response

    from argus.web_agent import WebAgent

    mock_browser = MagicMock()
    mock_browser.name = "browser"
    mock_browser.execute.return_value = browser_content

    with patch("argus.web_agent.BrowserTool", return_value=mock_browser):
        agent = WebAgent(llm=mock_llm, max_steps=2)

    agent.tools = {"browser": mock_browser}
    agent.tool_list = [mock_browser]
    agent.llm = mock_llm

    result = agent.run(Content(text="task"))
    assert result == "[max steps reached]"
    assert mock_llm.chat.call_count == 2


def test_unknown_tool_name_produces_error_content():
    """Calling a tool name not in tools dict puts error text into the ToolMessage."""
    tc = ToolCall(id="tc1", name="unknown_tool", arguments={})
    step1 = AssistantMessage(content=None, tool_calls=[tc])
    step2 = AssistantMessage(content="Error handled.", tool_calls=[])

    agent = make_web_agent([step1, step2])

    agent.run(Content(text="task"))
    tool_msgs = [m for m in agent._messages if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert "unknown tool" in tool_msgs[0].tool_result.content.text
    assert "unknown_tool" in tool_msgs[0].tool_result.content.text


def test_run_with_screenshot_returns_tuple():
    """run_with_screenshot returns (text, screenshot)."""
    screenshot_b64 = "myscreenshot"
    browser_content = Content(text="Navigated", images=[screenshot_b64])

    tc = ToolCall(id="tc1", name="browser", arguments={"action": "navigate", "url": "http://x"})
    step1 = AssistantMessage(content=None, tool_calls=[tc])
    step2 = AssistantMessage(content="Navigation complete.", tool_calls=[])

    agent = make_web_agent([step1, step2], tool_return_content=browser_content)

    text, screenshot = agent.run_with_screenshot(Content(text="navigate to x"))
    assert text == "Navigation complete."
    assert screenshot == screenshot_b64


def test_last_screenshot_reset_at_start_of_run():
    """_last_screenshot is None at the start of each run()."""
    step1 = AssistantMessage(content="done", tool_calls=[])
    agent = make_web_agent([step1])
    agent._last_screenshot = "stale_screenshot"

    agent.run(Content(text="task"))
    # No tool called so no new screenshot set; confirm it was reset at start
    # (it stays None since no tool call with image happened)
    assert agent._last_screenshot is None


def test_only_one_page_action_per_turn_and_all_calls_get_results():
    calls = [
        ToolCall(id="click1", name="browser", arguments={"action": "click", "x": 1, "y": 2}),
        ToolCall(id="click2", name="browser", arguments={"action": "click", "x": 3, "y": 4}),
        ToolCall(id="text", name="browser", arguments={"action": "get_text"}),
    ]
    agent = make_web_agent(
        [AssistantMessage(tool_calls=calls), AssistantMessage(content="done")],
        Content(text="observed", images=["frame"]),
    )
    agent.run(Content(text="task"))
    assert agent.browser.execute.call_count == 2
    results = [m.tool_result for m in agent._messages if isinstance(m, ToolMessage)]
    assert [result.tool_call_id for result in results] == ["click1", "click2", "text"]
    assert "skipped" in results[1].content.text
    assert agent._last_screenshot == "frame"


def test_page_action_budget_resets_next_turn():
    click = ToolCall(id="one", name="browser", arguments={"action": "click", "x": 1, "y": 2})
    agent = make_web_agent(
        [
            AssistantMessage(tool_calls=[click]),
            AssistantMessage(tool_calls=[click]),
            AssistantMessage(content="done"),
        ],
        Content(text="observed", images=["frame"]),
    )
    agent.run(Content(text="task"))
    assert agent.browser.execute.call_count == 2
