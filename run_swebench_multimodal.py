#!/usr/bin/env python3
"""Run Argus agent on SWE-bench Multimodal instances."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from datasets import load_dataset

from argus import Agent, EverMindMemory, WebAgent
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
        content.append({"type": "image", "image": {"url": url}})

    return content


def _build_web_task(problem_statement: str) -> str:
    """Build the text verification task prompt for the web-use agent."""
    return f"""
    A code agent has attempted to reproduce the following issue by starting a server on port 8080.
    Your job is to visit http://localhost:8080, observe the running page, and judge whether the
    issue has been correctly reproduced.

    VERIFICATION STEPS:
    1. Navigate to http://localhost:8080.
    2. Take a screenshot to observe the current page state.
    3. Compare what you see against the problem statement (and any reference images provided).
    4. If the page requires interaction to trigger the bug (e.g. a click, scroll, or input),
       perform those interactions and take additional screenshots as needed.
    5. Return your verdict on a single line in EXACTLY this format:
         VERDICT: REPRODUCED
       or
         VERDICT: NOT_REPRODUCED
       followed by a clear explanation of what you observed and why you reached that conclusion.

    IMPORTANT NOTES:
    - Judge based on visual appearance and behaviour, not on source code.
    - The reproduction does not need to be pixel-perfect; it just needs to demonstrate the
      core symptom described in the issue (e.g. wrong rendering, missing element, broken layout).
    - If the server is unreachable or returns an error page, verdict is NOT_REPRODUCED.
    - If reference images from the original issue are attached, use them for comparison.

    problem_statement:
    {problem_statement}
"""


def _build_web_task_with_images(instance: dict) -> str | list:
    """Build the web-agent verification task, attaching issue images when available.

    The issue images serve as visual reference so the agent can compare the original
    bug report screenshots against what is running at http://localhost:8080.

    Returns a plain string when there are no images, or a multimodal content list
    (text + image_url blocks) when images are present.
    """
    raw_images = json.loads(instance["image_assets"]).get("problem_statement") or []
    problem_statement = instance["problem_statement"]

    text = _build_web_task(problem_statement)

    if not raw_images:
        return text

    image_index = "\n".join(f"  Image {i}: {url}" for i, url in enumerate(raw_images, 1))
    text += (
        f"\n\n{len(raw_images)} reference image(s) from the original issue report are attached "
        f"below for comparison:\n{image_index}"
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


def _build_agent(cfg: AgentConfig, instance: dict) -> Agent:
    """Instantiate the agent with the appropriate tools, LLM, and memory (if enabled)."""
    shell = ShellTool(_docker_image(instance), workdir="/testbed", remove_on_cleanup=False)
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
        tools=[shell],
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

    for instance in dataset:
        instance_id = instance["instance_id"]
        logger.info("=== %s ===", instance_id)

        agent = _build_agent(cfg.agent, instance)
        agent.run(_build_task_with_images(instance))

        logger.info("--- Web verification for %s ---", instance_id)
        web_agent = _build_web_agent(cfg.web_agent, instance_id)
        verdict = web_agent.run(_build_web_task_with_images(instance))
        logger.info("[WebAgent] Verdict for %s: %s", instance_id, verdict)


if __name__ == "__main__":
    main()
