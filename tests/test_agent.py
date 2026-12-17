from __future__ import annotations

from typing import ClassVar
from unittest.mock import MagicMock

from swedive.agent import Agent
from swedive.data.content import Content
from swedive.data.message import (
    AssistantMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from swedive.tools.base import Tool

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class EchoTool(Tool):
    name = "echo"
    description = "Echoes input"
    parameters: ClassVar[dict] = {
        "type": "object",
        "properties": {"msg": {"type": "string"}},
        "required": ["msg"],
    }

    def execute(self, msg: str = "", **kwargs) -> Content:
        return Content(text=f"echo: {msg}")


def make_mock_llm(*responses: AssistantMessage) -> MagicMock:
    """Return a mock LLMClient whose chat() cycles through the given responses."""
    mock = MagicMock()
    mock.chat.side_effect = list(responses)
    return mock


# ---------------------------------------------------------------------------
# Agent.run() tests
# ---------------------------------------------------------------------------


def test_single_step_with_tool_call_returns_final_text():
    """LLM returns tool call → tool executes → LLM returns final text."""
    tc = ToolCall(id="tc1", name="echo", arguments={"msg": "hello"})
    step1 = AssistantMessage(content=None, tool_calls=[tc])
    step2 = AssistantMessage(content="Done.", tool_calls=[])

    mock_llm = make_mock_llm(step1, step2)
    agent = Agent(llm=mock_llm, tools=[EchoTool()], system_prompt="sys", max_steps=10)

    result = agent.run(Content(text="task"))
    assert result == "Done."
    assert mock_llm.chat.call_count == 2


def test_tool_not_found_produces_error_in_tool_message():
    """Calling an unknown tool name puts an error message in the conversation."""
    tc = ToolCall(id="tc1", name="nonexistent_tool", arguments={})
    step1 = AssistantMessage(content=None, tool_calls=[tc])
    step2 = AssistantMessage(content="Got error.", tool_calls=[])

    mock_llm = make_mock_llm(step1, step2)
    agent = Agent(llm=mock_llm, tools=[], max_steps=10)

    agent.run(Content(text="task"))
    # Find tool message in history
    tool_msgs = [m for m in agent._messages if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert "unknown tool" in tool_msgs[0].tool_result.content.text
    assert "nonexistent_tool" in tool_msgs[0].tool_result.content.text


def test_max_steps_reached_returns_sentinel():
    """When max_steps is exhausted and last message is not AssistantMessage, return sentinel."""
    # The LLM always returns a tool call — agent never escapes the loop
    tc = ToolCall(id="tc1", name="echo", arguments={"msg": "loop"})
    looping_response = AssistantMessage(content=None, tool_calls=[tc])

    mock_llm = MagicMock()
    mock_llm.chat.return_value = looping_response

    agent = Agent(llm=mock_llm, tools=[EchoTool()], max_steps=3)
    result = agent.run(Content(text="task"))
    assert result == "[max steps reached]"
    assert mock_llm.chat.call_count == 3


def test_tool_output_exceeds_threshold_calls_summarize(monkeypatch):
    """When tool output text exceeds summarize_threshold, _summarize_output is called."""
    big_output = "x" * 8000
    threshold = 7000

    class BigTool(Tool):
        name = "big"
        description = "returns big output"
        parameters: ClassVar[dict] = {"type": "object", "properties": {}}

        def execute(self, **kwargs) -> Content:
            return Content(text=big_output, images=["img1"])

    tc = ToolCall(id="tc1", name="big", arguments={})
    step1 = AssistantMessage(content=None, tool_calls=[tc])
    step2 = AssistantMessage(content="Summarized.", tool_calls=[])

    # The LLM is called twice: once for the main loop step1, once inside _summarize_output, then step2
    summary_response = AssistantMessage(content="Short summary.", tool_calls=[])
    mock_llm = make_mock_llm(step1, summary_response, step2)

    agent = Agent(llm=mock_llm, tools=[BigTool()], max_steps=10, summarize_threshold=threshold)

    # Spy on _summarize_output
    original_summarize = agent._summarize_output
    summarize_called = []

    def spy_summarize(tool_name, arguments, output):
        summarize_called.append((tool_name, output))
        return original_summarize(tool_name, arguments, output)

    monkeypatch.setattr(agent, "_summarize_output", spy_summarize)

    agent.run(Content(text="task"))
    assert len(summarize_called) == 1
    assert summarize_called[0][0] == "big"

    # Images must be preserved in the summarized Content
    tool_msgs = [m for m in agent._messages if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert "img1" in tool_msgs[0].tool_result.content.images


def test_conversation_history_built_correctly():
    """History should be: system → user → assistant(tool_calls) → tool → assistant(final)."""
    tc = ToolCall(id="tc1", name="echo", arguments={"msg": "hi"})
    step1 = AssistantMessage(content=None, tool_calls=[tc])
    step2 = AssistantMessage(content="Final.", tool_calls=[])

    mock_llm = make_mock_llm(step1, step2)
    agent = Agent(llm=mock_llm, tools=[EchoTool()], system_prompt="Be helpful.", max_steps=10)

    agent.run(Content(text="user task"))

    msgs = agent._messages
    assert isinstance(msgs[0], SystemMessage)
    assert msgs[0].content == "Be helpful."
    assert isinstance(msgs[1], UserMessage)
    assert msgs[1].content.text == "user task"
    assert isinstance(msgs[2], AssistantMessage)
    assert msgs[2].tool_calls[0].name == "echo"
    assert isinstance(msgs[3], ToolMessage)
    assert msgs[3].tool_result.content.text == "echo: hi"
    assert isinstance(msgs[4], AssistantMessage)
    assert msgs[4].content == "Final."
