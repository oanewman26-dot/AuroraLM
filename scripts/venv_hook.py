"""Run a git hook's tool with the project's own virtual environment.

The hooks in ``.pre-commit-config.yaml`` used to call ``python -m <tool>``,
which picks ``python`` from PATH. In a shell where ``.venv`` was not first on
PATH that was a system interpreter without ruff or mypy, and the commit or
push failed with "No module named ruff". This runs the tool with the
interpreter in ``.venv`` whatever PATH says. A clone with no ``.venv`` falls
back to the interpreter running this module, which is the old behaviour.

Standard library only, so any Python on PATH can start it:

    python -m scripts.venv_hook <module> [args...]
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def venv_python(root: Path = PROJECT_ROOT) -> Path | None:
    """The interpreter in ``root/.venv``, or ``None`` when there is none."""
    venv = root / ".venv"
    if os.name == "nt":
        candidate = venv / "Scripts" / "python.exe"
    else:
        candidate = venv / "bin" / "python"
    return candidate if candidate.is_file() else None


def tool_command(args: Sequence[str], root: Path = PROJECT_ROOT) -> list[str]:
    """The command that runs ``python -m <args>`` in the project's venv."""
    interpreter = venv_python(root)
    return [str(interpreter) if interpreter else sys.executable, "-m", *args]


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        sys.stderr.write("usage: python -m scripts.venv_hook <module> [args...]\n")
        return 2
    return subprocess.call(tool_command(args), cwd=PROJECT_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
