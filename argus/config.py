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


@dataclass
class Config:
    """Top-level Argus configuration."""

    llm: LLMConfig = field(default_factory=LLMConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)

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

        return cls(
            llm=LLMConfig(**{k: v for k, v in data.get("llm", {}).items()}),
            agent=AgentConfig(**{k: v for k, v in data.get("agent", {}).items()}),
            memory=MemoryConfig(**{k: v for k, v in data.get("memory", {}).items()}),
        )
