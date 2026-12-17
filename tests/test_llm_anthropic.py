from __future__ import annotations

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
from swedive.llm.anthropic import AnthropicClient

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_client() -> AnthropicClient:
    with patch("swedive.llm.anthropic.anthropic.Anthropic"):
        client = AnthropicClient(api_key="test-key")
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


def test_system_message_extracted_as_second_return_value():
    client = make_client()
    msgs = [SystemMessage(content="Be concise."), UserMessage(content=Content(text="hi"))]
    api_msgs, system = client._convert_messages(msgs)
    assert system == "Be concise."
    # system message should NOT appear in api_msgs
    assert all(m.get("role") != "system" for m in api_msgs)
    assert len(api_msgs) == 1
    assert api_msgs[0]["role"] == "user"


def test_single_tool_message_produces_single_user_message_with_one_block():
    client = make_client()
    msgs = [make_tool_message("tc1", "result text")]
    api_msgs, _ = client._convert_messages(msgs)
    assert len(api_msgs) == 1
    msg = api_msgs[0]
    assert msg["role"] == "user"
    assert len(msg["content"]) == 1
    block = msg["content"][0]
    assert block["type"] == "tool_result"
    assert block["tool_use_id"] == "tc1"
    assert block["content"] == "result text"


def test_two_consecutive_tool_messages_batched_into_single_user_message():
    """Anthropic must not get two consecutive user messages — batch them."""
    client = make_client()
    msgs = [
        make_tool_message("tc1", "result 1"),
        make_tool_message("tc2", "result 2"),
    ]
    api_msgs, _ = client._convert_messages(msgs)
    # Must be exactly one user message containing two tool_result blocks
    assert len(api_msgs) == 1
    msg = api_msgs[0]
    assert msg["role"] == "user"
    assert len(msg["content"]) == 2
    assert msg["content"][0]["tool_use_id"] == "tc1"
    assert msg["content"][1]["tool_use_id"] == "tc2"


def test_tool_message_with_images_content_is_list_with_image_blocks():
    client = make_client()
    msgs = [make_tool_message("tc1", "screenshot result", images=["imgB64"])]
    api_msgs, _ = client._convert_messages(msgs)
    assert len(api_msgs) == 1
    block = api_msgs[0]["content"][0]
    assert block["type"] == "tool_result"
    # content inside block should be a list with text + image
    inner = block["content"]
    assert isinstance(inner, list)
    text_blocks = [b for b in inner if b.get("type") == "text"]
    image_blocks = [b for b in inner if b.get("type") == "image"]
    assert len(text_blocks) == 1
    assert text_blocks[0]["text"] == "screenshot result"
    assert len(image_blocks) == 1
    assert image_blocks[0]["source"]["data"] == "imgB64"
    assert image_blocks[0]["source"]["media_type"] == "image/png"


def test_assistant_message_with_tool_calls_has_tool_use_blocks():
    client = make_client()
    tc = ToolCall(id="tc1", name="shell", arguments={"cmd": "ls"})
    msgs = [AssistantMessage(content="Calling shell now.", tool_calls=[tc])]
    api_msgs, _ = client._convert_messages(msgs)
    assert len(api_msgs) == 1
    msg = api_msgs[0]
    assert msg["role"] == "assistant"
    content = msg["content"]
    types = [b["type"] for b in content]
    assert "text" in types
    assert "tool_use" in types
    tool_use_block = next(b for b in content if b["type"] == "tool_use")
    assert tool_use_block["id"] == "tc1"
    assert tool_use_block["name"] == "shell"
    assert tool_use_block["input"] == {"cmd": "ls"}


def test_assistant_message_no_content_no_text_block():
    client = make_client()
    tc = ToolCall(id="tc1", name="shell", arguments={})
    msgs = [AssistantMessage(content=None, tool_calls=[tc])]
    api_msgs, _ = client._convert_messages(msgs)
    assert len(api_msgs) == 1
    content = api_msgs[0]["content"]
    text_blocks = [b for b in content if b.get("type") == "text"]
    assert len(text_blocks) == 0
    tool_use_blocks = [b for b in content if b.get("type") == "tool_use"]
    assert len(tool_use_blocks) == 1


# ---------------------------------------------------------------------------
# _do_chat test
# ---------------------------------------------------------------------------


def test_do_chat_calls_api_and_parses_response():
    client = make_client()

    # Build a fake text block
    fake_text_block = MagicMock()
    fake_text_block.type = "text"
    fake_text_block.text = "Here is the result."

    # Build a fake tool_use block
    fake_tool_block = MagicMock()
    fake_tool_block.type = "tool_use"
    fake_tool_block.id = "call_xyz"
    fake_tool_block.name = "shell"
    fake_tool_block.input = {"cmd": "pwd"}

    fake_response = MagicMock()
    fake_response.content = [fake_text_block, fake_tool_block]

    client.client.messages.create.return_value = fake_response

    from swedive.tools.base import Tool

    class FakeTool(Tool):
        name = "shell"
        description = "runs shell"
        parameters: ClassVar[dict] = {"type": "object", "properties": {}}

        def execute(self, **kwargs):
            return Content(text="ok")

    result = client._do_chat([UserMessage(content=Content(text="task"))], tools=[FakeTool()])
    assert isinstance(result, AssistantMessage)
    assert result.content == "Here is the result."
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].id == "call_xyz"
    assert result.tool_calls[0].name == "shell"
    assert result.tool_calls[0].arguments == {"cmd": "pwd"}
    client.client.messages.create.assert_called_once()
