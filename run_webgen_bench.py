#!/usr/bin/env python3
"""Run Argus agent on WebGen-Bench instances."""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from datasets import load_dataset

from argus import Agent, AskWebAgentTool, WebAgent
from argus.config import AgentConfig, Config, LLMConfig, WebAgentConfig
from argus.data.content import Content
from argus.llm.anthropic import AnthropicClient
from argus.llm.base import LLMClient
from argus.llm.openai import OpenAIClient
from argus.tools.checklist import ChecklistTool
from argus.tools.shell import ShellTool

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

DATASET_NAME = "luzimu/WebGen-Bench"
# General-purpose web dev image with Node 20 + Python 3
DEFAULT_DOCKER_IMAGE = "node:20-bookworm"


def _build_task(instruction: str, port: int, max_steps: int) -> str:
    """Build the agent prompt from a WebGen-Bench instruction."""
    return f"""
You are a skilled web developer. Your task is to build a fully working website from scratch
based on the specification below.

The website MUST be accessible at http://localhost:{port} when you are done.
Your working directory is /workspace — put all generated files there.

You have {max_steps} steps available. Use them wisely.

## Specification
{instruction}
"""


def _get_source_files(shell: ShellTool) -> str:
    """Return a git-style diff of all files created under /workspace."""
    if shell._container is None:
        return ""
    # git init + add everything + show staged diff to capture all new files
    result = shell._container.exec_run(
        [
            "bash",
            "-c",
            (
                "cd /workspace && git init -q && git add -A && "
                "git -c core.fileMode=false diff --staged"
            ),
        ]
    )
    return result.output.decode("utf-8", errors="replace")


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


def _build_web_agent(cfg: WebAgentConfig, instance_id: str) -> WebAgent:
    llm = _build_llm(cfg.LLM)
    log_dir = Path(cfg.log_dir) / instance_id if cfg.log_dir else None
    return WebAgent(
        llm=llm,
        system_prompt=cfg.system_prompt,
        max_steps=cfg.max_steps,
        log_dir=log_dir,
        headless=cfg.headless,
    )


def _build_agent(
    cfg: AgentConfig, instance: dict, port: int, web_agent: WebAgent, docker_image: str
) -> Agent:
    shell = ShellTool(
        docker_image,
        workdir="/workspace",
        remove_on_cleanup=True,
        port=port,
    )
    log_dir = Path(cfg.log_dir) / instance["id"] if cfg.log_dir else None
    llm = _build_llm(cfg.LLM)

    agent = Agent(
        llm=llm,
        tools=[ChecklistTool(), shell, AskWebAgentTool(web_agent)],
        system_prompt=cfg.system_prompt,
        max_steps=cfg.max_steps,
        log_dir=log_dir,
        summarize_threshold=cfg.summarize_threshold,
    )
    return agent


def _run_instance(
    cfg: Config,
    instance: dict,
    port: int,
    docker_image: str,
    predictions_file,
    file_lock: threading.Lock,
) -> None:
    instance_id = instance["id"]
    logger.info("=== %s starting (port %d) ===", instance_id, port)

    web_agent = _build_web_agent(cfg.web_agent, instance_id)
    agent = _build_agent(cfg.agent, instance, port, web_agent, docker_image)

    task = Content(text=_build_task(instance["instruction"], port, cfg.agent.max_steps))
    agent.run(task)

    logger.info("=== %s finished, saving results ===", instance_id)
    shell = next((t for t in agent.tool_list if isinstance(t, ShellTool)), None)
    source_patch = _get_source_files(shell) if shell is not None else ""

    record = json.dumps(
        {
            "instance_id": instance_id,
            "model_name_or_path": "Argus",
            "source_patch": source_patch,
            "instruction": instance["instruction"],
            "ui_instruct": instance["ui_instruct"],
        }
    )
    with file_lock:
        predictions_file.write(record + "\n")
        predictions_file.flush()
    logger.info("Prediction written for %s", instance_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Argus on WebGen-Bench")
    parser.add_argument("--config", default="webgen_bench.yaml", help="Path to config YAML")
    parser.add_argument("--split", default="test", help="Dataset split (test / train)")
    parser.add_argument(
        "--instance-ids",
        nargs="*",
        metavar="ID",
        help="Run only the specified instance IDs (runs all if omitted)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel workers (default: 1)",
    )
    parser.add_argument(
        "--docker-image",
        default=DEFAULT_DOCKER_IMAGE,
        help=f"Docker image for agent containers (default: {DEFAULT_DOCKER_IMAGE})",
    )
    args = parser.parse_args()

    cfg = Config.from_yaml(Path(__file__).parent / args.config)

    dataset = load_dataset(DATASET_NAME, split=args.split)
    if args.instance_ids:
        keep = set(args.instance_ids)
        dataset = dataset.filter(lambda x: x["id"] in keep)

    logger.info("Running %d instances with %d worker(s)", len(dataset), args.workers)

    predictions_path = Path(
        f"webgen_predictions_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    )
    file_lock = threading.Lock()

    used_ports: set[int] = set()
    instance_ports: list[int] = []
    for _ in dataset:
        port = random.randint(10000, 65535)
        while port in used_ports:
            port = random.randint(10000, 65535)
        used_ports.add(port)
        instance_ports.append(port)

    logger.info("Predictions will be written to %s", predictions_path)
    with predictions_path.open("a", encoding="utf-8") as predictions_file:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    _run_instance,
                    cfg,
                    instance,
                    port,
                    args.docker_image,
                    predictions_file,
                    file_lock,
                ): instance["id"]
                for instance, port in zip(dataset, instance_ports)
            }
            for future in as_completed(futures):
                instance_id = futures[future]
                try:
                    future.result()
                except Exception:
                    logger.exception("Instance %s failed", instance_id)


if __name__ == "__main__":
    main()
