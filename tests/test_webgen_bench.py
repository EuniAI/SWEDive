import io
import sys
import tarfile
from unittest.mock import Mock

import pytest
from datasets import Dataset

import run_webgen_bench as runner


def test_resume_rechecks_export_state(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result_dir = tmp_path / "result" / "sample"
    result_dir.mkdir(parents=True)
    dataset = Dataset.from_dict({"id": ["sample"]})
    monkeypatch.setattr(runner, "load_dataset", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(runner.Config, "from_yaml", lambda path: runner.Config())
    run = Mock()
    monkeypatch.setattr(runner, "_run_instance", run)
    monkeypatch.setattr(sys, "argv", ["run_webgen_bench.py", "--resume"])

    runner.main()
    run.assert_called_once()
    run.reset_mock()

    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as tar:
        tar.addfile(tarfile.TarInfo("workspace/index.html"))
    shell = Mock()
    shell._container.get_archive.return_value = ([archive.getvalue()], {})
    runner._save_workspace(shell, result_dir)
    assert (result_dir / "index.html").is_file()
    runner.main()
    run.assert_not_called()

    shell._container.get_archive.side_effect = OSError("interrupted")
    with pytest.raises(OSError, match="interrupted"):
        runner._save_workspace(shell, result_dir)
    runner.main()
    run.assert_called_once()


def test_missing_container_cannot_mark_export_complete(tmp_path):
    result_dir = tmp_path / "sample"
    with pytest.raises(RuntimeError, match="No container"):
        runner._save_workspace(Mock(_container=None), result_dir)
    assert not runner._completion_marker(result_dir).exists()
