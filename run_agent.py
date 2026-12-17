#!/usr/bin/env python3
"""General-purpose multimodal code agent entry point."""

from __future__ import annotations

import argparse
import base64
import logging
import random
from pathlib import Path

import requests

from swedive import Agent, AskWebAgentTool, EverMindMemory, WebAgent
from swedive.config import AgentConfig, Config, LLMConfig, WebAgentConfig
from swedive.data.content import Content
from swedive.llm.anthropic import AnthropicClient
from swedive.llm.base import LLMClient
from swedive.llm.openai import OpenAIClient
from swedive.tools.checklist import ChecklistTool
from swedive.tools.shell import ShellTool

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_DOCKER_IMAGE = "python:3.11"


def _load_image(source: str) -> str | None:
    """Load an image from a local path or URL and return base64-encoded bytes."""
    if source.startswith("http://") or source.startswith("https://"):
        try:
            resp = requests.get(source, timeout=15)
            resp.raise_for_status()
            return base64.b64encode(resp.content).decode()
        except Exception as exc:
            logger.warning("Failed to download image %s: %s", source, exc)
            return None
    path = Path(source)
    if not path.exists():
        logger.warning("Image file not found: %s", source)
        return None
    return base64.b64encode(path.read_bytes()).decode()


def _build_task(
    text: str, port: int, max_steps: int, images: list[str], working_dir: str
) -> Content:
    """Build the task Content, injecting runtime context and optionally attaching images."""
    preamble = (
        f"You have {max_steps} steps available. Use them wisely.\n"
        f"Your working directory inside the container is: {working_dir}. All your work should be done there.\n"
        f"A port has been reserved for you on the host: {port}. "
        f"If you need to run a server or web service, bind it to {port} inside the container.\n\n"
    )
    text = preamble + text
    if not images:
        return Content(text=text)
    loaded = [b64 for src in images if (b64 := _load_image(src)) is not None]
    if loaded:
        text += f"\n\n{len(loaded)} image(s) are attached after this text block."
    return Content(text=text, images=loaded)


def _build_llm(cfg: LLMConfig) -> LLMClient:
    provider = cfg.provider.lower()
    if provider == "anthropic":
        return AnthropicClient(
            model=cfg.model,
            api_key=cfg.api_key,
            base_url=cfg.base_url or None,
            temperature=cfg.temperature,
        )
    if provider == "openai":
        return OpenAIClient(
            model=cfg.model,
            api_key=cfg.api_key,
            base_url=cfg.base_url or None,
            temperature=cfg.temperature,
        )
    raise ValueError(f"Unknown LLM provider: {cfg.provider!r}. Supported: openai, anthropic")


def _build_web_agent(cfg: WebAgentConfig) -> WebAgent:
    llm = _build_llm(cfg.LLM)
    log_dir = Path(cfg.log_dir) if cfg.log_dir else None
    return WebAgent(
        llm=llm,
        system_prompt=cfg.system_prompt,
        max_steps=cfg.max_steps,
        log_dir=log_dir,
        headless=cfg.headless,
        enable_grid=cfg.enable_grid,
    )


def _build_agent(
    cfg: AgentConfig, docker_image: str, workdir: str, port: int, web_agent: WebAgent
) -> Agent:
    shell = ShellTool(docker_image, workdir=workdir, remove_on_cleanup=False, port=port)
    log_dir = Path(cfg.log_dir) if cfg.log_dir else None
    llm = _build_llm(cfg.LLM)

    memory = None
    if cfg.enable_memory:
        memory = EverMindMemory(
            user_id=cfg.Memory.user_id,
            base_url=cfg.Memory.base_url,
            api_key=cfg.Memory.api_key,
            retrieve_method=cfg.Memory.retrieve_method,
            top_k=cfg.Memory.top_k,
        )

    return Agent(
        llm=llm,
        tools=[ChecklistTool(), shell, AskWebAgentTool(web_agent)],
        system_prompt=cfg.system_prompt,
        max_steps=cfg.max_steps,
        log_dir=log_dir,
        memory=memory,
        summarize_threshold=cfg.summarize_threshold,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the SWEDive multimodal code agent on an arbitrary task."
    )
    parser.add_argument("--config", help="Path to config.yaml", required=True)
    parser.add_argument(
        "--docker",
        default=DEFAULT_DOCKER_IMAGE,
        metavar="IMAGE",
        help=f"Docker image to use (default: {DEFAULT_DOCKER_IMAGE})",
    )
    parser.add_argument(
        "--workdir",
        default="/workspace",
        metavar="DIR",
        help="Working directory inside the container (default: /workspace)",
    )
    parser.add_argument("--task", metavar="TEXT", help="Task description.", required=True)
    parser.add_argument(
        "--images",
        nargs="*",
        metavar="SRC",
        help="Image files or URLs to attach to the task (local paths or http(s):// URLs).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        metavar="PORT",
        help="Host port to expose from the container. Randomly assigned if omitted.",
    )
    args = parser.parse_args()

    # Resolve task text
    task_text = args.task

    port = args.port if args.port is not None else random.randint(10000, 65535)

    cfg = Config.from_yaml(Path(args.config))
    task = _build_task(task_text, port, cfg.agent.max_steps, args.images or [], args.workdir)

    logger.info("Docker image : %s", args.docker)
    logger.info("Workdir      : %s", args.workdir)
    logger.info("Port         : %d", port)
    logger.info("Max steps    : %d", cfg.agent.max_steps)
    logger.info("Images       : %d", len(task.images))

    web_agent = _build_web_agent(cfg.web_agent)
    agent = _build_agent(cfg.agent, args.docker, args.workdir, port, web_agent)

    agent.run(task)

    shell = next((t for t in agent.tool_list if isinstance(t, ShellTool)), None)
    if shell is not None:
        patch = shell.get_patch()
        if patch:
            logger.info("=== git diff (patch) ===\n%s", patch)
        shell.cleanup()

    logger.info("Done.")


if __name__ == "__main__":
    main()
