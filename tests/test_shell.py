from unittest.mock import patch

import pytest
from docker.errors import DockerException

from swedive.tools.shell import ShellTool


def test_cleanup_is_safe_when_docker_connection_fails():
    tool = ShellTool.__new__(ShellTool)
    with (
        patch("swedive.tools.shell.docker.from_env", side_effect=DockerException("unavailable")),
        pytest.raises(DockerException, match="unavailable"),
    ):
        tool.__init__("python:3.11")
    tool.cleanup()


@pytest.mark.parametrize("platform", [None, "linux/amd64"])
def test_shell_passes_platform_to_pull_and_run(platform):
    with (
        patch("swedive.tools.shell.docker.from_env") as from_env,
        patch("swedive.tools.shell.pexpect.spawn"),
    ):
        tool = ShellTool("test-image", platform=platform)
        try:
            tool._ensure_shell()
            kwargs = {"platform": platform} if platform else {}
            from_env.return_value.images.pull.assert_called_once_with("test-image", **kwargs)
            from_env.return_value.containers.run.assert_called_once_with(
                "test-image",
                command="sleep infinity",
                detach=True,
                tty=True,
                working_dir="/testbed",
                ports={"8080/tcp": 8080},
                **kwargs,
            )
        finally:
            tool.cleanup()
