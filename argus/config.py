from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()  # loads .env from the project root into os.environ


@dataclass
class LLMConfig:
    """Configuration for the LLM backend."""

    model: str = field(default_factory=lambda: os.environ.get("LLM_MODEL", "gpt-5"))
    api_key: str = field(default_factory=lambda: os.environ.get("LLM_API_KEY", ""))
    base_url: str = field(default_factory=lambda: os.environ.get("LLM_BASE_URL", ""))


@dataclass
class ShellConfig:
    """Configuration for the Docker-based ShellTool."""

    docker_image: str = field(default_factory=lambda: os.environ.get("SHELL_DOCKER_IMAGE", ""))
    workdir: str = field(default_factory=lambda: os.environ.get("SHELL_WORKDIR", "/testbed"))


@dataclass
class MemoryConfig:
    """Configuration for EverMind long-term memory (optional)."""

    user_id: str = field(default_factory=lambda: os.environ.get("EVERMIND_USER_ID", "default"))
    base_url: str = field(
        default_factory=lambda: os.environ.get("EVERMIND_BASE_URL", "http://localhost:1995/api/v1")
    )
    api_key: str | None = field(default_factory=lambda: os.environ.get("EVERMIND_API_KEY") or None)
    retrieve_method: str = "hybrid"
    top_k: int = 5


@dataclass
class AgentConfig:
    """Configuration for the Agent loop."""

    system_prompt: str = (
        "You are a helpful assistant that can interact multiple times with a computer shell "
        "to solve Software Engineering and programming tasks.\n"
        "Your response must contain exactly ONE bash code block with ONE command."
    )
    max_steps: int = field(default_factory=lambda: int(os.environ.get("AGENT_MAX_STEPS", "30")))
    log_dir: str | None = field(
        default_factory=lambda: os.environ.get("AGENT_LOG_DIR", "argus/logs/") or None
    )
    enable_memory: bool = field(
        default_factory=lambda: os.environ.get("AGENT_ENABLE_MEMORY", "false").lower() == "true"
    )


@dataclass
class Config:
    """Top-level Argus configuration."""

    llm: LLMConfig = field(default_factory=LLMConfig)
    shell: ShellConfig = field(default_factory=ShellConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
