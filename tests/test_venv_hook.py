"""The git hooks run their tools with the project's venv, not PATH's python."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "venv_hook", ROOT / "scripts" / "venv_hook.py"
)
assert _spec is not None and _spec.loader is not None
venv_hook = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(venv_hook)


def _fake_venv(root: Path) -> Path:
    if os.name == "nt":
        interpreter = root / ".venv" / "Scripts" / "python.exe"
    else:
        interpreter = root / ".venv" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_bytes(b"")
    return interpreter


def test_the_venv_interpreter_runs_the_tool_whatever_path_says(tmp_path: Path) -> None:
    interpreter = _fake_venv(tmp_path)
    command = venv_hook.tool_command(["ruff", "check"], tmp_path)
    assert command == [str(interpreter), "-m", "ruff", "check"]


def test_a_clone_without_a_venv_uses_the_running_interpreter(tmp_path: Path) -> None:
    command = venv_hook.tool_command(["mypy"], tmp_path)
    assert command == [sys.executable, "-m", "mypy"]


def test_no_tool_named_is_a_usage_error_not_a_bare_python(monkeypatch) -> None:
    called = False

    def fake_call(*_args, **_kwargs) -> int:
        nonlocal called
        called = True
        return 0

    monkeypatch.setattr(subprocess, "call", fake_call)
    assert venv_hook.main([]) == 2
    assert not called


def test_the_tool_runs_from_the_project_root_and_its_status_is_kept(
    monkeypatch,
) -> None:
    recorded_cmd: list[str] = []
    recorded_kwargs: dict[str, object] = {}

    def fake_call(cmd: list[str], **kwargs: object) -> int:
        recorded_cmd.extend(cmd)
        recorded_kwargs.update(kwargs)
        return 3

    monkeypatch.setattr(subprocess, "call", fake_call)
    assert venv_hook.main(["pytest", "-q"]) == 3
    assert recorded_cmd[-3:] == ["-m", "pytest", "-q"]
    assert recorded_kwargs == {"cwd": ROOT}
