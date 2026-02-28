#!/usr/bin/env python3
"""Run Argus agent on SWE-bench Multimodal instances."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from datasets import load_dataset

from argus import Agent, EverMindMemory
from argus.config import Config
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


def _build_task(problem_statement: str) -> str:
    """Build the text task prompt from a SWE-bench instance."""
    return f"""
    Please write a minimal application that runs at port 8080 to reproduce the following issue.
    Images related to the issue may also be provided, so please analyze the images if needed.
    The issue is related to the provided project, so please explore the project and understand the project first.
    After understanding the project, please reproduce the issue by writing a minimal application that runs at port 8080.

    IMPORTANT EXECUTION REQUIREMENTS:
    - Do NOT just describe or plan what to do. You must actually execute every step using your shell tool.
    - Write the necessary files (e.g. index.html, server script) by running shell commands (e.g. cat > file <<'EOF' ... EOF).
    - Actually start the server on port 8080 by running the start command via your shell tool.
    - The task is only complete when ALL of the following are confirmed:
      1. The server is responding on port 8080 (curl -s http://localhost:8080 returns HTTP 200).
      2. The returned page correctly reproduces the issue — run `curl -s http://localhost:8080`
         and inspect the HTML to verify:
         - There are no obvious errors (missing files, wrong paths, placeholder content).
         - You do NOT have to verify if exactly the bug is reproduced, just that the page looks like a reasonable attempt at reproducing the issue based on the problem statement and any provided images.
         - Your reproduction will be verified by a web-use agent later!
      3. If anything looks wrong, fix it and re-verify before declaring the task done.

    IMPORTANT LIBRARY VERSION REQUIREMENTS:
    - You MUST use the local project version of the library — do NOT use a version via npm/pip/CDN or use @latest from any CDN.
    - If the project needs a build step before it can be used, run that build step first, then reference the built artifact directly in your reproduction.

    problem_statement:
    {problem_statement}
"""


def _build_task_with_images(instance: dict) -> str | list:
    """Build the task prompt, attaching image_assets for VLM when available.

    Returns a plain string when there are no images, or a list of OpenAI-style
    multimodal content blocks (text + image_url) when images are present.
    """

    raw_images = json.loads(instance["image_assets"]).get("problem_statement") or []

    problem_statement = instance["problem_statement"]

    text = _build_task(problem_statement)

    if not raw_images:
        return text

    image_index = "\n".join(f"  Image {i}: {url}" for i, url in enumerate(raw_images, 1))
    text += (
        f"\n\n{len(raw_images)} image(s) are attached after this text block, "
        f"numbered in the order they appear in the issue description:\n{image_index}"
    )

    content: list = [{"type": "text", "text": text}]
    for url in raw_images:
        content.append({"type": "image", "image_url": {"url": url}})

    return content


def _build_llm(cfg: Config) -> LLMClient:
    """Instantiate the LLM client specified by cfg.llm.provider."""
    provider = cfg.llm.provider.lower()
    if provider == "anthropic":
        return AnthropicClient(
            model=cfg.llm.model,
            api_key=cfg.llm.api_key,
            base_url=cfg.llm.base_url or None,
            temperature=cfg.llm.temperature,
        )
    if provider == "openai":
        return OpenAIClient(
            model=cfg.llm.model,
            api_key=cfg.llm.api_key,
            base_url=cfg.llm.base_url or None,
            temperature=cfg.llm.temperature,
        )
    raise ValueError(f"Unknown LLM provider: {cfg.llm.provider!r}. Supported: openai, anthropic")


def _build_agent(
    cfg: Config, llm: LLMClient, instance: dict, memory: EverMindMemory | None
) -> tuple[Agent, ShellTool]:
    shell = ShellTool(_docker_image(instance), workdir="/testbed", remove_on_cleanup=False)
    log_dir = Path(cfg.agent.log_dir) / instance["instance_id"] if cfg.agent.log_dir else None
    agent = Agent(
        llm=llm,
        tools=[shell],
        system_prompt=cfg.agent.system_prompt,
        max_steps=cfg.agent.max_steps,
        log_dir=log_dir,
        memory=memory,
    )
    return agent, shell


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

    llm = _build_llm(cfg)

    memory = None
    if cfg.agent.enable_memory:
        memory = EverMindMemory(
            user_id=cfg.memory.user_id,
            base_url=cfg.memory.base_url,
            api_key=cfg.memory.api_key,
            retrieve_method=cfg.memory.retrieve_method,
            top_k=cfg.memory.top_k,
        )

    dataset = load_dataset(DATASET_NAME, split=args.split)
    if args.instance_ids:
        keep = set(args.instance_ids)
        dataset = dataset.filter(lambda x: x["instance_id"] in keep)

    logger.info("Running %d instances", len(dataset))

    for instance in dataset:
        instance_id = instance["instance_id"]
        logger.info("=== %s ===", instance_id)

        agent, shell = _build_agent(cfg, llm, instance, memory)
        agent.run(_build_task_with_images(instance))


if __name__ == "__main__":
    main()
