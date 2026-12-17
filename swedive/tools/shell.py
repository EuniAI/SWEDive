from __future__ import annotations

import logging
import uuid
from typing import ClassVar

import docker
import pexpect

from swedive.data.content import Content
from swedive.tools.base import Tool

logger = logging.getLogger(__name__)


class ShellTool(Tool):
    """Execute bash commands inside a Docker container via a persistent shell.

    All commands run in the same bash session, so environment variables,
    working directory changes, and other state persist across calls.
    """

    name = "shell"
    description = "Execute a bash command and return its output."
    parameters: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The bash command to execute.",
            },
        },
        "required": ["command"],
    }

    def __init__(
        self,
        image: str,
        timeout: int = 300,
        workdir: str = "/testbed",
        remove_on_cleanup: bool = True,
        port: int = 8080,
        platform: str | None = None,
    ):
        self.image = image
        self.platform = platform
        self.timeout = timeout
        self.workdir = workdir
        self.remove_on_cleanup = remove_on_cleanup
        self._container: docker.models.containers.Container | None = None
        self._shell: pexpect.spawn | None = None
        self._port: int = port
        self._client = docker.from_env()

    def get_patch(self) -> str | None:
        """Return the git diff of the working directory via docker exec, bypassing the pexpect shell."""
        if self._container is None:
            return None
        result = self._container.exec_run(
            ["bash", "-c", f"git -C {self.workdir} -c core.fileMode=false diff"]
        )
        return result.output.decode("utf-8", errors="replace")

    def _ensure_shell(self) -> pexpect.spawn:
        """Start the container and open a persistent bash shell."""
        if self._shell is not None and self._shell.isalive():
            return self._shell

        # Start container if needed
        if self._container is None:
            logger.info("Pulling image %s (may take a while)", self.image)
            platform_kwargs = {"platform": self.platform} if self.platform else {}
            self._client.images.pull(self.image, **platform_kwargs)
            logger.info("Starting container from image %s", self.image)
            self._container = self._client.containers.run(
                self.image,
                command="sleep infinity",
                detach=True,
                tty=True,
                working_dir=self.workdir,
                ports={f"{self._port}/tcp": self._port},
                **platform_kwargs,
            )

        # Open persistent shell via docker exec
        logger.info("Opening persistent shell in container %s", self._container.short_id)
        self._shell = pexpect.spawn(
            f"docker exec -it {self._container.id} bash",
            encoding="utf-8",
            timeout=self.timeout,
        )
        # Wait for initial prompt
        self._shell.expect([r"\$", r"#"], timeout=30)
        # cd to workdir
        self._shell.sendline(f"cd {self.workdir}")
        self._shell.expect([r"\$", r"#"], timeout=30)

        return self._shell

    def execute(self, *, command: str) -> Content:  # type: ignore[override]
        try:
            shell = self._ensure_shell()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to start shell: %s", exc)
            return Content(text=f"[error: failed to start shell: {exc}]")

        marker = f"__ARGUS_DONE_{uuid.uuid4().hex[:8]}__"

        try:
            shell.sendline(command)
            shell.sendline(f"echo {marker}$?")
            shell.expect(f"{marker}(\\d+)", timeout=self.timeout)

            exit_code = int(shell.match.group(1))
            raw_output = shell.before

            # Clean up: remove echoed command lines and marker line
            lines = raw_output.splitlines()
            clean_lines = []
            for line in lines:
                stripped = line.strip()
                if stripped == command.strip():
                    continue
                if marker in stripped:
                    continue
                clean_lines.append(line)
            output = "\n".join(clean_lines).strip()

            # Wait for next prompt so shell is ready
            shell.expect([r"\$", r"#"], timeout=10)

            if exit_code != 0:
                output += f"\n[exit code: {exit_code}]"
            return Content(text=output)

        except pexpect.TIMEOUT:
            # Kill stuck shell and restart next time
            logger.warning("Command timed out after %ds: %s", self.timeout, command)
            if self._shell:
                self._shell.close(force=True)
                self._shell = None
            return Content(text=f"[error: command timed out after {self.timeout}s]")

    def cleanup(self) -> None:
        """Close shell and optionally remove the container."""
        if self._shell is not None and self._shell.isalive():
            self._shell.close(force=True)
            self._shell = None
        if self._container is not None and self.remove_on_cleanup:
            logger.info("Removing container %s", self._container.short_id)
            self._container.remove(force=True)
            self._container = None

    def __del__(self):
        self.cleanup()
