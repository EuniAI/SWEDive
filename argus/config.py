from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class LLMConfig:
    """Configuration for the LLM backend."""

    provider: str = "openai"  # "openai" | "anthropic"
    model: str = "gpt-5"
    api_key: str = ""
    base_url: str = ""
    temperature: float | None = None


@dataclass
class MemoryConfig:
    """Configuration for EverMind long-term memory (optional)."""

    user_id: str = "default"
    base_url: str = "http://localhost:1995/api/v1"
    api_key: str | None = None
    retrieve_method: str = "hybrid"
    top_k: int = 5


@dataclass
class AgentConfig:
    """Configuration for the Agent loop."""

    system_prompt: str = (
        "You are a helpful assistant that can interact multiple times with a computer shell "
        "to solve programming tasks.\n"
        "You operate in a REPL (Read-Eval-Print Loop) environment where you must issue exactly "
        "ONE command at a time.\n"
        "Your response must contain exactly ONE bash code block with ONE command "
        "(or commands connected with && or ||).\n"
        "Please explain your reasoning process for each action you made.\n"
    )
    max_steps: int = 30
    log_dir: str | None = "logs/"
    enable_memory: bool = False
    LLM: LLMConfig = field(default_factory=LLMConfig)
    Memory: MemoryConfig = field(default_factory=MemoryConfig)


@dataclass
class WebAgentConfig:
    """Configuration for the web-use verification agent."""

    system_prompt: str = (
        "You are a web browsing agent with the ability to navigate pages, take screenshots,"
        "click elements, type text, and scroll.\n\n"
        "TASK to do: Navigate to a URL, take a screenshot, and describe what you see. "
        "Report the visual appearance of the page clearly and concisely so the caller can decide whether to make changes.\n\n"
        "General rules:\n"
        "- Always navigate to the URL first, then take a screenshot before drawing conclusions.\n"
        "- If the server is unreachable or the page doesn't appear as expected, check console log and report that immediately.\n"
        "- Base your judgement on visual appearance and behaviour, not on source code.\n"
    )
    headless: bool = True
    max_steps: int = 20
    log_dir: str | None = "logs/"
    enable_memory: bool = False
    LLM: LLMConfig = field(default_factory=LLMConfig)
    Memory: MemoryConfig = field(default_factory=MemoryConfig)


@dataclass
class Config:
    """Top-level Argus configuration."""

    agent: AgentConfig = field(default_factory=AgentConfig)
    web_agent: WebAgentConfig = field(default_factory=WebAgentConfig)

    @classmethod
    def from_yaml(cls, path: str | Path = "config.yaml") -> Config:
        """Load configuration from a YAML file.

        Missing keys fall back to dataclass defaults.

        Args:
            path: Path to the YAML config file.

        Returns:
            A fully populated Config instance.
        """
        data: dict[str, Any] = {}
        with open(path) as f:
            data = yaml.safe_load(f) or {}

        def _load_agent(d: dict) -> AgentConfig:
            d = d.copy()
            if "LLM" in d and isinstance(d["LLM"], dict):
                d["LLM"] = LLMConfig(**d["LLM"])
            if "Memory" in d and isinstance(d["Memory"], dict):
                d["Memory"] = MemoryConfig(**d["Memory"])
            return AgentConfig(**d)

        def _load_web_agent(d: dict) -> WebAgentConfig:
            d = d.copy()
            if "LLM" in d and isinstance(d["LLM"], dict):
                d["LLM"] = LLMConfig(**d["LLM"])
            if "Memory" in d and isinstance(d["Memory"], dict):
                d["Memory"] = MemoryConfig(**d["Memory"])
            return WebAgentConfig(**d)

        return cls(
            agent=_load_agent(data.get("agent", {})),
            web_agent=_load_web_agent(data.get("web_agent", {})),
        )
