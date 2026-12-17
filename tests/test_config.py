from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from swedive.config import AgentConfig, Config, LLMConfig, MemoryConfig, WebAgentConfig

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def write_yaml(tmp_path: Path, content: str) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(textwrap.dedent(content))
    return p


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_full_config_loads_correctly(tmp_path):
    cfg_file = write_yaml(
        tmp_path,
        """
        agent:
          system_prompt: "You are a coder."
          max_steps: 50
          log_dir: "my_logs/"
          enable_memory: true
          LLM:
            provider: anthropic
            model: claude-3-haiku
            api_key: sk-ant-123
            base_url: ""
          Memory:
            user_id: alice
            top_k: 10

        web_agent:
          system_prompt: "You are a browser."
          headless: false
          enable_grid: false
          max_steps: 15
          log_dir: "web_logs/"
          LLM:
            provider: openai
            model: gpt-4o
            api_key: sk-oai-abc
        """,
    )
    config = Config.from_yaml(cfg_file)

    assert isinstance(config.agent, AgentConfig)
    assert config.agent.system_prompt == "You are a coder."
    assert config.agent.max_steps == 50
    assert config.agent.log_dir == "my_logs/"
    assert config.agent.enable_memory is True

    assert isinstance(config.agent.LLM, LLMConfig)
    assert config.agent.LLM.provider == "anthropic"
    assert config.agent.LLM.model == "claude-3-haiku"
    assert config.agent.LLM.api_key == "sk-ant-123"

    assert isinstance(config.agent.Memory, MemoryConfig)
    assert config.agent.Memory.user_id == "alice"
    assert config.agent.Memory.top_k == 10

    assert isinstance(config.web_agent, WebAgentConfig)
    assert config.web_agent.system_prompt == "You are a browser."
    assert config.web_agent.headless is False
    assert config.web_agent.enable_grid is False
    assert config.web_agent.max_steps == 15
    assert config.web_agent.LLM.provider == "openai"
    assert config.web_agent.LLM.api_key == "sk-oai-abc"


def test_missing_sections_fall_back_to_defaults(tmp_path):
    cfg_file = write_yaml(tmp_path, "{}")
    config = Config.from_yaml(cfg_file)

    assert isinstance(config.agent, AgentConfig)
    assert config.agent.system_prompt == ""
    assert config.agent.max_steps == 80  # dataclass default
    assert config.agent.enable_memory is False

    assert isinstance(config.agent.LLM, LLMConfig)
    assert config.agent.LLM.provider == "openai"

    assert isinstance(config.web_agent, WebAgentConfig)
    assert config.web_agent.max_steps == 20  # dataclass default
    assert config.web_agent.enable_grid is True


def test_nested_llm_config_loads(tmp_path):
    cfg_file = write_yaml(
        tmp_path,
        """
        agent:
          LLM:
            provider: anthropic
            model: claude-opus
            api_key: sk-test
            base_url: https://custom.endpoint
            temperature: 0.7
        """,
    )
    config = Config.from_yaml(cfg_file)
    llm = config.agent.LLM
    assert isinstance(llm, LLMConfig)
    assert llm.provider == "anthropic"
    assert llm.model == "claude-opus"
    assert llm.api_key == "sk-test"
    assert llm.base_url == "https://custom.endpoint"
    assert llm.temperature == pytest.approx(0.7)


def test_partial_agent_config_keeps_defaults_for_missing_keys(tmp_path):
    """Only providing a subset of agent keys; the rest default."""
    cfg_file = write_yaml(
        tmp_path,
        """
        agent:
          max_steps: 5
        """,
    )
    config = Config.from_yaml(cfg_file)
    assert config.agent.max_steps == 5
    assert config.agent.system_prompt == ""
    assert config.agent.log_dir == "logs/"
