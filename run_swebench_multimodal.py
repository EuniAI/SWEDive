#!/usr/bin/env python3
"""Run SWEDive agent on SWE-bench Multimodal instances."""

from __future__ import annotations

import argparse
import base64
import datetime
import json
import logging
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from datasets import load_dataset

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

DATASET_NAME = "SWE-bench/SWE-bench_Multimodal"


def _docker_image(instance: dict) -> str:
    """Return the Docker image name for a SWE-bench Multimodal instance."""
    return f"swebench/sweb.eval.x86_64.{instance['repo'].split('/')[0].lower()}_1776_{instance['instance_id'].split('__')[-1].lower()}"


def _build_task(problem_statement: str, port: int, max_steps: int) -> str:
    """Build the text task prompt from a SWE-bench instance."""
    return f"""
    You are a software engineer tasked with fixing the following issue in a project.
    
    I have uploaded the project in /testbed, and you are now already in the /testbed directory in the terminal.
    
    Images related to the issue may also be provided, so please analyze the images if needed.
    The issue is related to the provided project, so please explore the project and understand the project first.
    After the issue is fixed, you do NOT have to commit your code changes using git!
    You only have {max_steps} steps available to fix the issue, so use them wisely!
    
    Recommended Workflow:
      1. Analyze the codebase by finding and reading relevant files
      2. Create a minimal application running at port {port} to reproduce the issue
      3. Edit the source code to resolve the issue
      4. Verify your fix works by using your reproduction application again
      5. Test edge cases to ensure your fix is robust

    IMPORTANT REQUIREMENTS FOR REPRODUCTION APPLICATION:
    - Do NOT run blocking commands that take more than 90 seconds. Start servers/processes in the background (e.g. append & or use nohup) and return immediately.
    - The reproduction task is only complete when ALL of the following are confirmed:
      1. The server is responding on port {port} (curl -s http://localhost:{port} returns HTTP 200).
      2. The returned page correctly reproduces the issue. Use the ask_web_agent tool to verify the page appearance and confirm the issue is reproduced based on the problem statement and any provided images.
      3. If anything looks wrong based on the web agent's feedback, fix it and call ask_web_agent
         again to re-verify before declaring the task done.
      4. If the project has a dev server or specific instructions to run the application, follow those instructions for your reproduction.
      5. If the project does not have a dev server or specific instructions, you need to create a minimal reproduction application in /testbed/repro/.

    IMPORTANT LIBRARY VERSION REQUIREMENTS FOR REPRODUCTION APPLICATION:
    - You MUST use the local project version of the library — do NOT use a version via npm/pip/CDN or use @latest from any CDN.
    - If the project needs a build step before it can be used, run that build step first, then reference the built artifact directly in your reproduction.
    - Do NOT install new packages (npm install, yarn add, pip install, etc.) inside the project directory — this would modify lock files and pollute the patch.

    issue description:
    {problem_statement}
    
    You MUST make changes to the source code and fix the issue!
"""


def _fetch_image_b64(url: str) -> str | None:
    """Download an image URL and return its base64-encoded PNG bytes."""
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        return base64.b64encode(resp.content).decode()
    except requests.RequestException as exc:
        logger.warning("Failed to download image %s: %s", url, exc)
        return None


def _build_task_with_images(instance: dict, port: int, max_steps: int) -> Content:
    """Build the task prompt as a ``Content`` object, downloading any image assets."""
    image_assets = instance["image_assets"]
    if isinstance(image_assets, str):
        image_assets = json.loads(image_assets)
    raw_images: list[str] = (image_assets or {}).get("problem_statement") or []
    text = _build_task(instance["problem_statement"], port, max_steps)

    if not raw_images:
        return Content(text=text)

    image_index = "\n".join(f"  Image {i}: {url}" for i, url in enumerate(raw_images, 1))
    text += (
        f"\n\n{len(raw_images)} image(s) are attached after this text block, "
        f"numbered in the order they appear in the issue description:\n{image_index}"
    )

    images = [b64 for url in raw_images if (b64 := _fetch_image_b64(url)) is not None]
    return Content(text=text, images=images)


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
        _docker_image(instance),
        workdir="/testbed",
        remove_on_cleanup=True,
        port=port,
        platform="linux/amd64",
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
        tools=[ChecklistTool(), shell, AskWebAgentTool(web_agent)],
        system_prompt=cfg.system_prompt,
        max_steps=cfg.max_steps,
        log_dir=log_dir,
        memory=memory,
        summarize_threshold=cfg.summarize_threshold,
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
        enable_grid=cfg.enable_grid,
    )


def _run_instance(
    cfg: Config, instance: dict, port: int, predictions_file, file_lock: threading.Lock
) -> None:
    """Run a single SWE-bench instance and write its prediction."""
    instance_id = instance["instance_id"]
    logger.info("=== %s starting (port %d) ===", instance_id, port)

    web_agent = _build_web_agent(cfg.web_agent, instance_id)
    agent = _build_agent(cfg.agent, instance, port, web_agent)
    agent.run(_build_task_with_images(instance, port, cfg.agent.max_steps))

    logger.info("=== %s finished, saving results ===", instance_id)
    shell = next((t for t in agent.tool_list if isinstance(t, ShellTool)), None)
    if shell is not None:
        patch = shell.get_patch() or ""
        record = json.dumps(
            {
                "instance_id": instance_id,
                "model_name_or_path": "SWEDive",
                "model_patch": patch,
            }
        )
        with file_lock:
            predictions_file.write(record + "\n")
            predictions_file.flush()
        logger.info("Patch written to predictions for %s", instance_id)


def _completed_ids(path: Path) -> set[str]:
    """Validate a predictions file and collect saved instance IDs."""
    completed = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict) or not isinstance(record.get("instance_id"), str):
                    raise ValueError("missing instance_id")  # noqa: TRY004
                if not isinstance(record.get("model_patch"), str):
                    raise ValueError("missing model_patch")  # noqa: TRY004
            except ValueError as exc:
                raise ValueError(f"Invalid prediction at {path}:{line_number}: {exc}") from exc
            completed.add(record["instance_id"])
    return completed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SWEDive on SWE-bench Multimodal")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--split", default="test", help="Dataset split (test / dev)")
    parser.add_argument(
        "--resume", type=Path, help="Skip saved instances and append to this existing JSONL file"
    )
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
    args = parser.parse_args()
    completed = _completed_ids(args.resume) if args.resume else set()

    cfg = Config.from_yaml(Path(__file__).parent / args.config)

    dataset = load_dataset(DATASET_NAME, split=args.split)
    if args.instance_ids:
        keep = set(args.instance_ids)
        dataset = dataset.filter(lambda x: x["instance_id"] in keep)
    if args.resume:
        before = len(dataset)
        dataset = dataset.filter(lambda x: x["instance_id"] not in completed)
        logger.info("Resuming: %d saved, %d remaining", before - len(dataset), len(dataset))
    if not len(dataset):
        logger.info("No instances remaining")
        return

    logger.info("Running %d instances with %d worker(s)", len(dataset), args.workers)

    predictions_path = args.resume or Path(
        f"predictions_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    )
    file_lock = threading.Lock()

    # Assign a unique port to each instance up front (thread-safe: done before threads start)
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
        if args.resume and predictions_path.stat().st_size:
            with predictions_path.open("rb") as source:
                source.seek(-1, 2)
                if source.read(1) != b"\n":
                    predictions_file.write("\n")
                    predictions_file.flush()
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    _run_instance, cfg, instance, port, predictions_file, file_lock
                ): instance["instance_id"]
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
