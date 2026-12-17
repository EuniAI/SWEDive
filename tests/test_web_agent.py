from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from swedive.data.content import Content
from swedive.data.message import AssistantMessage, ToolCall, ToolMessage
from swedive.web_agent import WebAgent


def observation(identifier="obs_1", image="frame"):
    return Content(
        text=f'Observed\nObservation: {{"observation_id": "{identifier}"}}', images=[image]
    )


def verdict(status="pass", ids=None, passed=True):
    return AssistantMessage(
        content=json.dumps(
            {
                "status": status,
                "summary": "Verified result",
                "checks": [{"expected": "Saved message", "observed": "Saved", "passed": passed}],
                "evidence_ids": ["obs_1"] if ids is None else ids,
            }
        )
    )


def action(name="screenshot", identifier="tool1"):
    return ToolCall(id=identifier, name="browser", arguments={"action": name})


def make_agent(responses, outputs=(), max_steps=10):
    llm = MagicMock()
    llm.chat.side_effect = responses
    browser = MagicMock()
    browser.name = "browser"
    browser.execute.side_effect = outputs
    with patch("swedive.web_agent.BrowserTool", return_value=browser):
        agent = WebAgent(llm=llm, max_steps=max_steps)
    return agent


@pytest.mark.parametrize("enable_grid", [True, False])
def test_grid_setting_is_forwarded_to_browser(enable_grid):
    with patch("swedive.web_agent.BrowserTool") as browser_class:
        WebAgent(llm=MagicMock(), headless=False, enable_grid=enable_grid)
    browser_class.assert_called_once_with(headless=False, enable_grid=enable_grid)


def test_valid_pass_returns_structured_result_and_cited_image():
    agent = make_agent([AssistantMessage(tool_calls=[action()]), verdict()], [observation()])
    text, image = agent.run_with_screenshot(Content(text="task"))
    result = json.loads(text)
    assert result["status"] == "pass"
    assert result["reason"] == "verified"
    assert result["evidence_ids"] == ["obs_1"]
    assert image == "frame"
    assert agent.last_result.to_json() == text


def test_failed_check_returns_fail():
    agent = make_agent(
        [AssistantMessage(tool_calls=[action()]), verdict("fail", passed=False)], [observation()]
    )
    result = json.loads(agent.run(Content(text="task")))
    assert result["status"] == "fail"
    assert result["reason"] == "check_failed"


@pytest.mark.parametrize(
    "completion",
    [
        AssistantMessage(content="Looks good!"),
        AssistantMessage(content='{"status":"pass"}'),
        verdict(ids=["invented"]),
        verdict(passed=False),
        verdict("fail", passed=True),
    ],
)
def test_invalid_completion_is_rejected_and_can_be_corrected(completion):
    agent = make_agent(
        [AssistantMessage(tool_calls=[action()]), completion, verdict()], [observation()]
    )
    assert json.loads(agent.run(Content(text="task")))["status"] == "pass"
    assert agent.llm.chat.call_count == 3
    assert any(
        "Completion rejected" in getattr(getattr(m, "content", None), "text", "")
        for m in agent._messages
    )


def test_missing_post_action_image_requires_new_evidence():
    agent = make_agent(
        [
            AssistantMessage(tool_calls=[action()]),
            AssistantMessage(tool_calls=[action("click")]),
            verdict(),
            AssistantMessage(tool_calls=[action()]),
            verdict(ids=["obs_2"]),
        ],
        [observation(), Content(text="Observation unavailable"), observation("obs_2", "new")],
    )
    text, image = agent.run_with_screenshot(Content(text="task"))
    assert json.loads(text)["evidence_ids"] == ["obs_2"]
    assert image == "new"
    assert agent.llm.chat.call_count == 5


def test_old_evidence_cannot_replace_latest_but_can_be_used_for_comparison():
    agent = make_agent(
        [
            AssistantMessage(tool_calls=[action()]),
            AssistantMessage(tool_calls=[action("click")]),
            verdict(),
            verdict(ids=["obs_1", "obs_2"]),
        ],
        [observation(), observation("obs_2", "new")],
    )
    text, image = agent.run_with_screenshot(Content(text="task"))
    assert json.loads(text)["evidence_ids"] == ["obs_1", "obs_2"]
    assert image == "new"
    assert agent.llm.chat.call_count == 4


def test_budget_exhaustion_never_attaches_stale_image():
    agent = make_agent(
        [
            AssistantMessage(tool_calls=[action()]),
            AssistantMessage(tool_calls=[action("click")]),
        ],
        [observation(), RuntimeError("capture failed")],
        max_steps=2,
    )
    text, image = agent.run_with_screenshot(Content(text="task"))
    assert json.loads(text)["reason"] == "max_steps_reached"
    assert json.loads(text)["status"] == "inconclusive"
    assert image is None


def test_navigation_failure_is_inconclusive_even_with_error_page_image():
    error_page = observation()
    error_page.text = "[action error: connection refused]" + error_page.text
    agent = make_agent(
        [
            AssistantMessage(tool_calls=[action("navigate")]),
            verdict(),
            verdict("inconclusive"),
        ],
        [error_page],
    )
    result = json.loads(agent.run(Content(text="task")))
    assert result["status"] == "inconclusive"
    assert result["reason"] == "navigation_failed"
    assert agent.llm.chat.call_count == 3


def test_successful_navigation_clears_failure():
    agent = make_agent(
        [
            AssistantMessage(tool_calls=[action("navigate")]),
            AssistantMessage(tool_calls=[action("navigate")]),
            verdict(),
        ],
        [Content(text="[action error: connection refused]"), observation()],
    )
    assert json.loads(agent.run(Content(text="task")))["status"] == "pass"


def test_inconclusive_without_evidence_is_allowed():
    agent = make_agent([verdict("inconclusive", ids=[])])
    text, image = agent.run_with_screenshot(Content(text="task"))
    assert json.loads(text)["reason"] == "insufficient_evidence"
    assert image is None


def test_evidence_cannot_be_reused_across_runs():
    agent = make_agent(
        [
            AssistantMessage(tool_calls=[action()]),
            verdict(),
            verdict(),
            verdict("inconclusive", ids=[]),
        ],
        [observation()],
    )
    agent.run(Content(text="first"))
    text, image = agent.run_with_screenshot(Content(text="second"))
    assert json.loads(text)["status"] == "inconclusive"
    assert image is None


def test_unknown_tool_and_skipped_actions_have_paired_results():
    calls = [
        action("click", "a"),
        action("click", "b"),
        ToolCall(id="c", name="unknown", arguments={}),
    ]
    agent = make_agent([AssistantMessage(tool_calls=calls), verdict()], [observation()])
    agent.run(Content(text="task"))
    results = [m.tool_result for m in agent._messages if isinstance(m, ToolMessage)]
    assert [r.tool_call_id for r in results] == ["a", "b", "c"]
    assert "skipped" in results[1].content.text
    assert "unknown tool" in results[2].content.text
    assert agent.browser.execute.call_count == 1


def test_zero_budget_and_model_error_are_structured():
    zero = make_agent([], max_steps=0)
    assert json.loads(zero.run(Content(text="task")))["reason"] == "max_steps_reached"
    failed = make_agent([RuntimeError("API unavailable")])
    assert json.loads(failed.run(Content(text="task")))["reason"] == "llm_error"


def test_final_verdict_is_saved_in_trajectory(tmp_path):
    agent = make_agent([verdict("inconclusive", ids=[])])
    agent.log_dir = tmp_path
    result = agent.run(Content(text="task"))
    trajectory = json.loads(agent._log_file.read_text())
    assert trajectory[-1]["content"] == result


@pytest.mark.parametrize(
    "patch_value",
    [
        {"checks": []},
        {"checks": [{"expected": "x", "observed": "y", "passed": "true"}]},
        {"checks": [None]},
        {"checks": [{"expected": "", "observed": "y", "passed": True}]},
        {"evidence_ids": [123]},
        {"summary": ""},
    ],
)
def test_malformed_fields_cannot_pass(patch_value):
    from swedive.data.verification import VerificationResult

    payload = json.loads(verdict().content)
    payload.update(patch_value)
    with pytest.raises(ValueError):
        VerificationResult.from_completion(json.dumps(payload))


def test_delegation_forwards_validated_verdict_and_only_current_image():
    from swedive.tools.ask_web_agent import AskWebAgentTool

    agent = make_agent(
        [
            AssistantMessage(tool_calls=[action()]),
            AssistantMessage(tool_calls=[action("click")]),
            verdict("inconclusive", ids=["obs_1"]),
        ],
        [observation(), Content(text="Observation unavailable")],
    )
    result = AskWebAgentTool(agent).execute("http://localhost")
    assert json.loads(result.text)["status"] == "inconclusive"
    assert not result.images


def test_call_limit_returns_structured_inconclusive():
    from swedive.tools.ask_web_agent import AskWebAgentTool

    agent = make_agent([])
    result = AskWebAgentTool(agent, max_calls=0).execute("http://localhost")
    assert json.loads(result.text)["reason"] == "call_limit_reached"
    assert json.loads(result.text)["status"] == "inconclusive"
    agent.llm.chat.assert_not_called()
