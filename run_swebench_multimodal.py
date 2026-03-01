#!/usr/bin/env python3
"""Run Argus agent on SWE-bench Multimodal instances."""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

from datasets import load_dataset

from argus import Agent, AskWebAgentTool, EverMindMemory, WebAgent
from argus.config import AgentConfig, Config, LLMConfig, WebAgentConfig
from argus.llm.anthropic import AnthropicClient
from argus.llm.base import LLMClient
from argus.llm.openai import OpenAIClient
from argus.tools.shell import ShellTool

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

DATASET_NAME = "SWE-bench/SWE-bench_Multimodal"


def _docker_image(instance: dict) -> str:
    """Return the Docker image name for a SWE-bench Multimodal instance."""
    return f"swebench/sweb.eval.x86_64.{instance['repo'].split('/')[0].lower()}_1776_{instance['instance_id'].split('__')[-1].lower()}"


def _build_task(problem_statement: str, port: int) -> str:
    """Build the text task prompt from a SWE-bench instance."""
    return f"""
    Please write a minimal application that runs at port {port} to reproduce the following issue.
    Images related to the issue may also be provided, so please analyze the images if needed.
    The issue is related to the provided project, so please explore the project and understand the project first.
    After understanding the project, please reproduce the issue by writing a minimal application that runs at port {port}.

    IMPORTANT EXECUTION REQUIREMENTS:
    - Do NOT just describe or plan what to do. You must actually execute every step using your shell tool.
    - Do NOT run blocking commands that take more than 60 seconds. Start servers/processes in the background (e.g. append & or use nohup) and return immediately.
    - Write the necessary files (e.g. index.html, server script) by running shell commands (e.g. cat > file <<'EOF' ... EOF).
    - Actually start the server on port {port} by running the start command via your shell tool in the background (append & to the command).
    - The task is only complete when ALL of the following are confirmed:
      1. The server is responding on port {port} (curl -s http://localhost:{port} returns HTTP 200).
      2. The returned page correctly reproduces the issue. Use the ask_web_agent tool to get a
         visual screenshot and description of the running page:
           ask_web_agent(url="http://localhost:{port}", question="<what to look for>")
         The web agent will navigate to the URL, take a screenshot, and describe what it sees.
         Use its feedback to judge whether the reproduction looks correct and to fix any problems.
         IMPORTANT: you may call ask_web_agent at most 5 times in total — use these calls wisely
         (e.g. only after the server is confirmed up, and after each meaningful fix).
      3. If anything looks wrong based on the web agent's feedback, fix it and call ask_web_agent
         again to re-verify before declaring the task done.

    IMPORTANT LIBRARY VERSION REQUIREMENTS:
    - You MUST use the local project version of the library — do NOT use a version via npm/pip/CDN or use @latest from any CDN.
    - If the project needs a build step before it can be used, run that build step first, then reference the built artifact directly in your reproduction.

    problem_statement:
    {problem_statement}
"""


def _build_resolve_task(problem_statement: str) -> str:
    """Build the text task prompt for fixing the reproduced issue."""
    return f"""
    The following issue has been reproduced in the project at /testbed.
    Your task is to fix the issue by modifying the project source files.

    STEPS:
    1. Explore the project structure and understand the codebase.
    2. Identify the root cause of the issue.
    3. Apply a minimal fix to the relevant source files.
    4. Run existing tests (if any) to confirm nothing is broken.
    5. Output a git diff of your changes with: git diff

    IMPORTANT:
    - Fix only what is necessary to resolve the issue. Do not refactor unrelated code.
    - The fix must be applied to the project source in /testbed.

    problem_statement:
    {problem_statement}
"""


def _build_resolve_task_with_images(instance: dict) -> str | list:
    """Build the resolve task prompt, attaching issue images when available."""
    raw_images = json.loads(instance["image_assets"]).get("problem_statement") or []
    problem_statement = instance["problem_statement"]

    text = _build_resolve_task(problem_statement)

    if not raw_images:
        return text

    image_index = "\n".join(f"  Image {i}: {url}" for i, url in enumerate(raw_images, 1))
    text += (
        f"\n\n{len(raw_images)} image(s) are attached after this text block, "
        f"numbered in the order they appear in the issue description:\n{image_index}"
    )

    content: list = [{"type": "text", "text": text}]
    for url in raw_images:
        content.append({"type": "image", "image": {"url": url}})

    return content


def _build_task_with_images(instance: dict, port: int) -> str | list:
    """Build the task prompt, attaching image_assets for VLM when available.

    Returns a plain string when there are no images, or a list of OpenAI-style
    multimodal content blocks (text + image_url) when images are present.
    """

    raw_images = json.loads(instance["image_assets"]).get("problem_statement") or []

    problem_statement = instance["problem_statement"]

    text = _build_task(problem_statement, port)

    if not raw_images:
        return text

    image_index = "\n".join(f"  Image {i}: {url}" for i, url in enumerate(raw_images, 1))
    text += (
        f"\n\n{len(raw_images)} image(s) are attached after this text block, "
        f"numbered in the order they appear in the issue description:\n{image_index}"
    )

    content: list = [{"type": "text", "text": text}]
    for url in raw_images:
        content.append({"type": "image", "image": {"url": url}})

    return content


def _build_llm(cfg: LLMConfig) -> LLMClient:
    """Instantiate the LLM client."""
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


def _build_agent(cfg: AgentConfig, instance: dict, port: int, web_agent: WebAgent) -> Agent:
    """Instantiate the agent with the appropriate tools, LLM, and memory (if enabled)."""
    shell = ShellTool(
        _docker_image(instance), workdir="/testbed", remove_on_cleanup=False, port=port
    )
    log_dir = Path(cfg.log_dir) / instance["instance_id"] if cfg.log_dir else None
    llm = _build_llm(cfg.LLM)

    if cfg.enable_memory:
        memory = EverMindMemory(
            user_id=cfg.Memory.user_id,
            base_url=cfg.Memory.base_url,
            api_key=cfg.Memory.api_key,
            retrieve_method=cfg.Memory.retrieve_method,
            top_k=cfg.Memory.top_k,
        )
    else:
        memory = None

    agent = Agent(
        llm=llm,
        tools=[shell, AskWebAgentTool(web_agent)],
        system_prompt=cfg.system_prompt,
        max_steps=cfg.max_steps,
        log_dir=log_dir,
        memory=memory,
    )
    return agent


def _build_web_agent(cfg: WebAgentConfig, instance_id: str) -> WebAgent:
    """Instantiate the WebAgent for screenshot-based issue verification."""
    llm = _build_llm(cfg.LLM)
    log_dir = Path(cfg.log_dir) / instance_id if cfg.log_dir else None
    return WebAgent(
        llm=llm,
        system_prompt=cfg.system_prompt,
        max_steps=cfg.max_steps,
        log_dir=log_dir,
        headless=cfg.headless,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Argus on SWE-bench Multimodal")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--split", default="test", help="Dataset split (test / dev)")
    parser.add_argument(
        "--instance-ids",
        nargs="*",
        metavar="ID",
        help="Run only the specified instance IDs (runs all if omitted)",
    )
    args = parser.parse_args()

    cfg = Config.from_yaml(Path(__file__).parent / args.config)

    dataset = load_dataset(DATASET_NAME, split=args.split)
    if args.instance_ids:
        keep = set(args.instance_ids)
        dataset = dataset.filter(lambda x: x["instance_id"] in keep)

    logger.info("Running %d instances", len(dataset))

    used_port = []
    for instance in dataset:
        instance_id = instance["instance_id"]
        logger.info("=== %s ===", instance_id)

        # Find an available port for this instance's server to run on.
        port = random.randint(10000, 65535)
        while port in used_port:
            port = random.randint(10000, 65535)
        used_port.append(port)

        web_agent = _build_web_agent(cfg.web_agent, instance_id)
        agent = _build_agent(cfg.agent, instance, port, web_agent)
        agent.run(_build_task_with_images(instance, port))


if __name__ == "__main__":
    main()
