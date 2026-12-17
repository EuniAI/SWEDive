from __future__ import annotations

import json
from typing import ClassVar
from unittest.mock import MagicMock, patch

from swedive.data.content import Content
from swedive.data.message import (
    AssistantMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
    ToolResult,
    UserMessage,
)
from swedive.llm.openai import OpenAIClient

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_client() -> OpenAIClient:
    """Return an OpenAIClient with a mocked underlying openai.OpenAI client."""
    with patch("swedive.llm.openai.openai.OpenAI"):
        client = OpenAIClient(api_key="test-key")
    return client


def make_tool_message(tool_call_id: str, text: str, images: list[str] | None = None) -> ToolMessage:
    return ToolMessage(
        tool_result=ToolResult(
            tool_call_id=tool_call_id,
            content=Content(text=text, images=images or []),
        )
    )


# ---------------------------------------------------------------------------
# _convert_messages tests
# ---------------------------------------------------------------------------


def test_system_message_converts_to_role_system():
    client = make_client()
    msgs = [SystemMessage(content="You are helpful.")]
    api_msgs, system = client._convert_messages(msgs)
    assert system is None
    assert len(api_msgs) == 1
    assert api_msgs[0] == {"role": "system", "content": "You are helpful."}


def test_user_message_text_only():
    client = make_client()
    msgs = [UserMessage(content=Content(text="Hello"))]
    api_msgs, _ = client._convert_messages(msgs)
    assert len(api_msgs) == 1
    assert api_msgs[0]["role"] == "user"
    assert api_msgs[0]["content"] == "Hello"


def test_user_message_with_images():
    client = make_client()
    msgs = [
        UserMessage(content=Content(text="Look at this", images=["base64data1", "base64data2"]))
    ]
    api_msgs, _ = client._convert_messages(msgs)
    assert len(api_msgs) == 1
    msg = api_msgs[0]
    assert msg["role"] == "user"
    content = msg["content"]
    assert isinstance(content, list)
    assert content[0] == {"type": "text", "text": "Look at this"}
    assert content[1]["type"] == "image_url"
    assert "base64data1" in content[1]["image_url"]["url"]
    assert content[2]["type"] == "image_url"
    assert "base64data2" in content[2]["image_url"]["url"]


def test_assistant_message_with_content_only():
    client = make_client()
    msgs = [AssistantMessage(content="I can help with that.")]
    api_msgs, _ = client._convert_messages(msgs)
    assert len(api_msgs) == 1
    msg = api_msgs[0]
    assert msg["role"] == "assistant"
    assert msg["content"] == "I can help with that."
    assert "tool_calls" not in msg


def test_assistant_message_with_tool_calls_only():
    client = make_client()
    tc = ToolCall(id="tc1", name="shell", arguments={"cmd": "ls"})
    msgs = [AssistantMessage(content=None, tool_calls=[tc])]
    api_msgs, _ = client._convert_messages(msgs)
    assert len(api_msgs) == 1
    msg = api_msgs[0]
    assert msg["role"] == "assistant"
    assert "content" not in msg
    assert len(msg["tool_calls"]) == 1
    assert msg["tool_calls"][0]["id"] == "tc1"
    assert msg["tool_calls"][0]["function"]["name"] == "shell"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"cmd": "ls"}


def test_tool_message_text_only_no_extra_user_message():
    client = make_client()
    msgs = [make_tool_message("tc1", "output here")]
    api_msgs, _ = client._convert_messages(msgs)
    # Only one tool message, no extra user message appended
    assert len(api_msgs) == 1
    assert api_msgs[0]["role"] == "tool"
    assert api_msgs[0]["tool_call_id"] == "tc1"
    assert api_msgs[0]["content"] == "output here"


def test_tool_message_with_images_appends_user_message():
    client = make_client()
    msgs = [make_tool_message("tc1", "output here", images=["img1b64"])]
    api_msgs, _ = client._convert_messages(msgs)
    # Should have tool message + extra user message with image
    assert len(api_msgs) == 2
    assert api_msgs[0]["role"] == "tool"
    extra = api_msgs[1]
    assert extra["role"] == "user"
    assert isinstance(extra["content"], list)
    assert extra["content"][0]["type"] == "image_url"
    assert "img1b64" in extra["content"][0]["image_url"]["url"]


def test_two_consecutive_tool_messages_second_has_image():
    """Both tool results come first, then ONE combined user message with only the image from msg2."""
    client = make_client()
    msgs = [
        make_tool_message("tc1", "result 1"),
        make_tool_message("tc2", "result 2", images=["img2b64"]),
    ]
    api_msgs, _ = client._convert_messages(msgs)
    # 2 tool messages + 1 combined user message
    assert len(api_msgs) == 3
    assert api_msgs[0]["role"] == "tool"
    assert api_msgs[0]["tool_call_id"] == "tc1"
    assert api_msgs[1]["role"] == "tool"
    assert api_msgs[1]["tool_call_id"] == "tc2"
    extra = api_msgs[2]
    assert extra["role"] == "user"
    assert isinstance(extra["content"], list)
    assert len(extra["content"]) == 1
    assert "img2b64" in extra["content"][0]["image_url"]["url"]


def test_two_consecutive_tool_messages_both_with_images():
    """Both tool results come first, then ONE combined user message with ALL images."""
    client = make_client()
    msgs = [
        make_tool_message("tc1", "result 1", images=["imgA"]),
        make_tool_message("tc2", "result 2", images=["imgB"]),
    ]
    api_msgs, _ = client._convert_messages(msgs)
    assert len(api_msgs) == 3
    assert api_msgs[0]["role"] == "tool"
    assert api_msgs[1]["role"] == "tool"
    extra = api_msgs[2]
    assert extra["role"] == "user"
    urls = [blk["image_url"]["url"] for blk in extra["content"]]
    assert any("imgA" in u for u in urls)
    assert any("imgB" in u for u in urls)


def test_tool_message_with_image_in_middle_of_conversation():
    """system → user → assistant → tool(with image) → assistant
    The extra user image message must be between the tool result and the second assistant."""
    client = make_client()
    tc = ToolCall(id="tc1", name="shell", arguments={})
    msgs = [
        SystemMessage(content="sys"),
        UserMessage(content=Content(text="task")),
        AssistantMessage(content=None, tool_calls=[tc]),
        make_tool_message("tc1", "tool output", images=["screenshotB64"]),
        AssistantMessage(content="final answer"),
    ]
    api_msgs, _ = client._convert_messages(msgs)
    # Expected order: system, user, assistant(tool_calls), tool, user(image), assistant(final)
    assert len(api_msgs) == 6
    roles = [m["role"] for m in api_msgs]
    assert roles == ["system", "user", "assistant", "tool", "user", "assistant"]
    assert api_msgs[4]["role"] == "user"
    assert isinstance(api_msgs[4]["content"], list)
    assert "screenshotB64" in api_msgs[4]["content"][0]["image_url"]["url"]
    assert api_msgs[5]["content"] == "final answer"


# ---------------------------------------------------------------------------
# _do_chat test
# ---------------------------------------------------------------------------


def test_do_chat_calls_api_and_parses_response():
    client = make_client()

    # Build a fake response object
    fake_tc = MagicMock()
    fake_tc.id = "call_abc"
    fake_tc.function.name = "shell"
    fake_tc.function.arguments = json.dumps({"cmd": "echo hi"})

    fake_choice = MagicMock()
    fake_choice.content = "Here is my response"
    fake_choice.tool_calls = [fake_tc]

    fake_response = MagicMock()
    fake_response.choices = [MagicMock(message=fake_choice)]

    client.client.chat.completions.create.return_value = fake_response

    from swedive.tools.base import Tool

    class FakeTool(Tool):
        name = "shell"
        description = "runs shell"
        parameters: ClassVar[dict] = {"type": "object", "properties": {}}

        def execute(self, **kwargs):
            return Content(text="ok")

    result = client._do_chat([UserMessage(content=Content(text="hi"))], tools=[FakeTool()])
    assert isinstance(result, AssistantMessage)
    assert result.content == "Here is my response"
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].id == "call_abc"
    assert result.tool_calls[0].name == "shell"
    assert result.tool_calls[0].arguments == {"cmd": "echo hi"}
    client.client.chat.completions.create.assert_called_once()
