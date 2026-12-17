from __future__ import annotations

import json
from unittest.mock import call, patch

import pytest

from run_swebench_multimodal import _build_task_with_images, _build_web_agent, _completed_ids, main
from swedive.config import WebAgentConfig


@pytest.mark.parametrize("enable_grid", [True, False])
def test_build_web_agent_forwards_grid_setting(enable_grid):
    cfg = WebAgentConfig(enable_grid=enable_grid)
    with (
        patch("run_swebench_multimodal._build_llm"),
        patch("run_swebench_multimodal.WebAgent") as web_agent,
    ):
        _build_web_agent(cfg, "test-instance")
    assert web_agent.call_args.kwargs["enable_grid"] is enable_grid


@pytest.mark.parametrize("serialized", [False, True])
def test_build_task_with_dict_or_json_image_assets(serialized):
    urls = ["https://example.com/one.png", "https://example.com/two.png"]
    assets = {"problem_statement": urls}
    instance = {
        "problem_statement": "Fix the layout",
        "image_assets": json.dumps(assets) if serialized else assets,
    }
    with patch("run_swebench_multimodal._fetch_image_b64", side_effect=["img1", "img2"]) as fetch:
        task = _build_task_with_images(instance, port=8080, max_steps=80)

    assert task.images == ["img1", "img2"]
    assert "Fix the layout" in task.text
    assert f"Image 1: {urls[0]}" in task.text
    assert f"Image 2: {urls[1]}" in task.text
    assert fetch.call_args_list == [call(url) for url in urls]


@pytest.mark.parametrize("assets", [None, {}, {"problem_statement": None}, "{}", "null"])
def test_build_task_without_images(assets):
    instance = {"problem_statement": "Fix the layout", "image_assets": assets}
    with patch("run_swebench_multimodal._fetch_image_b64") as fetch:
        task = _build_task_with_images(instance, port=8080, max_steps=80)

    assert task.images == []
    assert "Fix the layout" in task.text
    fetch.assert_not_called()


@pytest.mark.parametrize("bad_line", ['{"instance_id":', "{}", "[]"])
def test_resume_rejects_invalid_records(tmp_path, bad_line):
    path = tmp_path / "predictions.jsonl"
    path.write_text(bad_line)
    with pytest.raises(ValueError, match="Invalid prediction"):
        _completed_ids(path)


@pytest.mark.parametrize("all_done", [False, True])
def test_resume_skips_saved_instances_and_appends(tmp_path, all_done):
    from datasets import Dataset

    path = tmp_path / "predictions.jsonl"
    original = json.dumps({"instance_id": "done", "model_patch": ""})
    path.write_text(original)
    dataset = Dataset.from_dict({"instance_id": ["done"] if all_done else ["done", "todo"]})

    def save_prediction(cfg, instance, port, output, lock):
        output.write(json.dumps({"instance_id": instance["instance_id"], "model_patch": "fix"}))

    with (
        patch("sys.argv", ["runner", "--resume", str(path)]),
        patch("run_swebench_multimodal.Config.from_yaml"),
        patch("run_swebench_multimodal.load_dataset", return_value=dataset),
        patch("run_swebench_multimodal._run_instance", side_effect=save_prediction) as run,
    ):
        main()

    assert path.read_text().startswith(original)
    assert _completed_ids(path) == ({"done"} if all_done else {"done", "todo"})
    assert run.call_count == (0 if all_done else 1)
    if not all_done:
        assert run.call_args.args[1]["instance_id"] == "todo"
