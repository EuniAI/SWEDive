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

    system_prompt: str = ""
    max_steps: int = 80
    log_dir: str | None = "logs/"
    enable_memory: bool = False
    summarize_threshold: int = 7000
    LLM: LLMConfig = field(default_factory=LLMConfig)
    Memory: MemoryConfig = field(default_factory=MemoryConfig)


@dataclass
class WebAgentConfig:
    """Configuration for the web-use verification agent."""

    system_prompt: str = ""
    headless: bool = True
    enable_grid: bool = True
    max_steps: int = 20
    log_dir: str | None = "logs/"
    enable_memory: bool = False
    LLM: LLMConfig = field(default_factory=LLMConfig)
    Memory: MemoryConfig = field(default_factory=MemoryConfig)


@dataclass
class Config:
    """Top-level SWEDive configuration."""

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
