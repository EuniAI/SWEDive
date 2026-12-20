#!/usr/bin/env python3
"""Run SWEDive agent on WebGen-Bench instances."""

from __future__ import annotations

import argparse
import io
import logging
import random
import tarfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from datasets import load_dataset

from swedive import Agent, AskWebAgentTool, WebAgent
from swedive.config import AgentConfig, Config, LLMConfig, WebAgentConfig
from swedive.data.content import Content
from swedive.llm.anthropic import AnthropicClient
from swedive.llm.base import LLMClient
from swedive.llm.openai import OpenAIClient
from swedive.tools.checklist import ChecklistTool
from swedive.tools.shell import ShellTool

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

## Mandatory Output Requirements
Your project MUST satisfy BOTH of the following or it will be considered invalid:

1. **Node.js project** — `/workspace/package.json` must exist and contain a `scripts.dev`
   or `scripts.start` entry that starts the server.

2. **Port printed on startup** — when the server starts, it MUST print a line containing
   `http://localhost:{port}` to stdout/stderr so the port can be auto-detected.

## Tech Stack (MANDATORY)
You MUST use **React + Vite**.
Bootstrap the project by running these commands **one at a time** (do NOT chain them):

1. `no | npx --yes create-vite@latest . --template react`
2. `npm install`

Then install additional packages as needed for the spec:
- **UI components**: Ant Design for forms, modals, tables, etc.
- **Routing**: React Router if multiple pages are needed
- **Icons**: lucide-react or react-icons

The Vite dev server must listen on port {port}. Set this in `vite.config.js`:
```js
import {{ defineConfig }} from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({{
  plugins: [react()],
  server: {{
    host: '0.0.0.0',
    port: {port}
  }}
}})
```
To start the server, use `setsid` to detach it from the terminal — otherwise background processes
may interfere with the shell session and cause hangs:
```
setsid npm run dev > /tmp/vite.log 2>&1 &
```
Then confirm it started successfully by checking the log file.

Aim for a clean layout, good typography, proper spacing, and intuitive interactions.

## Specification
{instruction}
"""


def _completion_marker(result_dir: Path) -> Path:
    return result_dir.parent / ".completed" / result_dir.name


def _save_workspace(shell: ShellTool, result_dir: Path) -> None:
    """Copy all files from /workspace in the container to result_dir."""
    marker = _completion_marker(result_dir)
    marker.unlink(missing_ok=True)
    if shell._container is None:
        raise RuntimeError("No container available for workspace export")

    result_dir.mkdir(parents=True, exist_ok=True)
    bits, _ = shell._container.get_archive("/workspace")

    buf = io.BytesIO()
    for chunk in bits:
        buf.write(chunk)
    buf.seek(0)

    with tarfile.open(fileobj=buf) as tar:
        for member in tar.getmembers():
            parts = Path(member.name).parts
            if not parts or parts[0] != "workspace":
                continue
            if len(parts) == 1:
                continue  # skip the root "workspace" entry itself
            member.name = str(Path(*parts[1:]))
            tar.extract(member, path=result_dir)

    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()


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
        enable_grid=cfg.enable_grid,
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
) -> None:
    instance_id = instance["id"]
    logger.info("=== %s starting (port %d) ===", instance_id, port)

    web_agent = _build_web_agent(cfg.web_agent, instance_id)
    agent = _build_agent(cfg.agent, instance, port, web_agent, docker_image)

    task = Content(text=_build_task(instance["instruction"], port, cfg.agent.max_steps))
    agent.run(task)

    logger.info("=== %s finished, saving results ===", instance_id)
    shell = next((t for t in agent.tool_list if isinstance(t, ShellTool)), None)
    result_dir = Path("result") / instance_id
    if shell is not None:
        _save_workspace(shell, result_dir)
        logger.info("Workspace saved to %s", result_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SWEDive on WebGen-Bench")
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
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip successfully exported workspaces; older unmarked results are retried",
    )
    args = parser.parse_args()

    cfg = Config.from_yaml(Path(__file__).parent / args.config)

    dataset = load_dataset(DATASET_NAME, split=args.split)
    if args.instance_ids:
        keep = set(args.instance_ids)
        dataset = dataset.filter(lambda x: x["id"] in keep)
    if args.resume:
        def needs_export(instance: dict) -> bool:
            result_dir = Path("result") / instance["id"]
            return not (result_dir.is_dir() and _completion_marker(result_dir).is_file())

        dataset = dataset.filter(needs_export, load_from_cache_file=False)
        logger.info("Resume mode: skipping already-completed instances")

    logger.info("Running %d instances with %d worker(s)", len(dataset), args.workers)

    used_ports: set[int] = set()
    instance_ports: list[int] = []
    for _ in dataset:
        port = random.randint(10000, 65535)
        while port in used_ports:
            port = random.randint(10000, 65535)
        used_ports.add(port)
        instance_ports.append(port)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                _run_instance,
                cfg,
                instance,
                port,
                args.docker_image,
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
