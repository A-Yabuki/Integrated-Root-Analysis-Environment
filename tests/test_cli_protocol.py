from __future__ import annotations

import io
import json
from pathlib import Path

from annotator.classes import ClassDefinition
from irae_cli.cli import run
from irae_cli.commands import CommandOutcome
from irae_cli.project import load_project
from irae_cli.protocol import ExitCode, load_request, request_parameters


def test_cli_writes_one_json_result_and_jsonl_events(monkeypatch) -> None:
    request = io.StringIO(
        json.dumps(
            {
                "schema_version": "1.0",
                "command": "infer",
                "parameters": {"project": "project.json", "checkpoint": "model.zip", "output_dir": "out"},
            }
        )
    )
    stdout = io.StringIO()
    stderr = io.StringIO()

    def fake_run(command, parameters, events):
        assert command == "infer"
        assert parameters["checkpoint"] == "model.zip"
        events.emit("progress", command=command, current=1, total=1)
        return CommandOutcome({"processed_images": 1})

    monkeypatch.setattr("irae_cli.cli.run_command", fake_run)

    exit_code = run(["infer", "--request", "-"], stdin=request, stdout=stdout, stderr=stderr)

    assert exit_code == ExitCode.SUCCESS
    response_lines = stdout.getvalue().splitlines()
    assert len(response_lines) == 1
    response = json.loads(response_lines[0])
    assert response["status"] == "ok"
    assert response["result"]["processed_images"] == 1
    events = [json.loads(line) for line in stderr.getvalue().splitlines()]
    assert [event["event"] for event in events] == ["command_started", "progress", "command_completed"]


def test_cli_command_line_values_override_request(monkeypatch) -> None:
    request = io.StringIO(json.dumps({"command": "infer", "parameters": {"device": "cpu", "output_dir": "json-out"}}))
    captured = {}

    def fake_run(_command, parameters, _events):
        captured.update(parameters)
        return CommandOutcome({})

    monkeypatch.setattr("irae_cli.cli.run_command", fake_run)

    exit_code = run(
        ["infer", "--request", "-", "--device", "cuda:1", "--output-dir", "cli-out", "--no-events"],
        stdin=request,
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )

    assert exit_code == ExitCode.SUCCESS
    assert captured["device"] == "cuda:1"
    assert captured["output_dir"] == "cli-out"


def test_cli_returns_json_for_usage_error() -> None:
    stdout = io.StringIO()

    exit_code = run([], stdout=stdout, stderr=io.StringIO())

    assert exit_code == ExitCode.USAGE
    response = json.loads(stdout.getvalue())
    assert response["status"] == "error"
    assert response["error"]["code"] == "command_required"


def test_cli_partial_outcome_uses_stable_exit_code(monkeypatch) -> None:
    monkeypatch.setattr("irae_cli.cli.run_command", lambda *_args: CommandOutcome({"processed_images": 1}, partial=True))
    stdout = io.StringIO()

    exit_code = run(["infer", "--no-events"], stdout=stdout, stderr=io.StringIO())

    assert exit_code == ExitCode.PARTIAL
    assert json.loads(stdout.getvalue())["status"] == "partial"


def test_train_parser_accepts_non_interactive_runtime_options(monkeypatch) -> None:
    captured = {}

    def fake_run(command, parameters, _events):
        captured["command"] = command
        captured["parameters"] = parameters
        return CommandOutcome({})

    monkeypatch.setattr("irae_cli.cli.run_command", fake_run)

    exit_code = run(
        [
            "train",
            "--project",
            "project.json",
            "--output-dir",
            "training",
            "--epochs",
            "20",
            "--model-name",
            "unet",
            "--device",
            "cuda",
            "--gpu-ids",
            "0",
            "1",
            "--batch-size",
            "8",
            "--no-events",
        ],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )

    assert exit_code == ExitCode.SUCCESS
    assert captured["command"] == "train"
    assert captured["parameters"]["epochs"] == 20
    assert captured["parameters"]["model_name"] == "unet"
    assert captured["parameters"]["gpu_ids"] == [0, 1]
    assert captured["parameters"]["batch_size"] == 8


def test_request_command_mismatch_is_rejected() -> None:
    payload = load_request("-", stdin=io.StringIO('{"command":"evaluate","parameters":{}}'))

    try:
        request_parameters(payload, "infer")
    except Exception as exc:
        assert getattr(exc, "code", None) == "command_mismatch"
    else:
        raise AssertionError("A mismatched request command must fail.")


def test_load_project_resolves_relative_directories(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    project_path = tmp_path / "project.json"
    project_path.write_text(
        json.dumps(
            {
                "name": "sample",
                "image_dir": "images",
                "label_dir": "labels",
                "classes": [ClassDefinition(0, "background", 0, 1, False, "#000000").to_dict()],
            }
        ),
        encoding="utf-8",
    )

    loaded = load_project(project_path)

    assert loaded.profile.image_dir == image_dir.resolve()
    assert loaded.profile.label_dir == (tmp_path / "labels").resolve()
