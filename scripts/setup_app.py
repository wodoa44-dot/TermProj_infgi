"""Prepare the Windows CPU Room Planner environment and official checkpoints.

Run from any directory with Python and an existing Conda installation.
Existing environments are reused; incompatible ones are never removed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
ENV_NAME = "roomplanner"
PYTHON_VERSION = "3.14.2"


def find_conda() -> str:
    """Locate Conda's executable without requiring an activated environment."""

    candidates = [
        os.environ.get("CONDA_EXE"),
        shutil.which("conda.exe")
    ]

    for directory in ("miniconda3", "anaconda3", "miniforge3"):
        candidates.append(
            str(Path.home() / directory / "Scripts" / "conda.exe")
        )

    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate

    raise RuntimeError(
        "Conda was not found. Install Miniconda or use a Conda terminal."
    )


def run(
    command: list[str],
    *,
    capture: bool = False
) -> subprocess.CompletedProcess:
    """Run a setup stage and stop immediately if it fails."""

    if not capture:
        print(
            "Running:",
            subprocess.list2cmdline(command),
            flush=True
        )

    return subprocess.run(
        command,
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=capture
    )


def prepare_environment(conda: str) -> Path:
    """Create the pinned environment only if it does not already exist."""

    result = run(
        [conda, "env", "list", "--json"],
        capture=True
    )

    paths = [
        Path(path)
        for path in json.loads(result.stdout)["envs"]
    ]

    matches = [
        path for path in paths
        if path.name.casefold() == ENV_NAME.casefold()
    ]

    if len(matches) > 1:
        raise RuntimeError(
            "Multiple roomplanner environments found; "
            "resolve the ambiguity first."
        )

    # Create a new environment if necessary.
    if not matches:
        run([
            conda,
            "create",
            "--name",
            ENV_NAME,
            f"python={PYTHON_VERSION}",
            "-y"
        ])

        result = run(
            [conda, "env", "list", "--json"],
            capture=True
        )

        matches = [
            Path(path)
            for path in json.loads(result.stdout)["envs"]
            if Path(path).name.casefold() == ENV_NAME.casefold()
        ]

    if len(matches) != 1:
        raise RuntimeError(
            "Could not locate the roomplanner environment."
        )

    prefix = matches[0]

    # Verify the Python version of the selected environment.
    version = run([
        conda,
        "run",
        "--prefix",
        str(prefix),
        "python",
        "-c",
        "import sys; print('.'.join(map(str, sys.version_info[:3])))"
    ], capture=True).stdout.strip()

    if not version.startswith("3.14."):
        raise RuntimeError(
            f"Existing roomplanner uses Python {version}; "
            "expected 3.14.x. No environment was removed."
        )

    print(
        f"Using {prefix} (Python {version})",
        flush=True
    )

    return prefix


def main() -> None:

    if os.name != "nt":
        raise RuntimeError(
            "This setup targets the repository's Windows CPU environment."
        )

    conda = find_conda()

    # Step 1. Prepare the Conda environment.
    print(
        "[1/4] Prepare Conda environment",
        flush=True
    )

    prefix = prepare_environment(conda)

    python = [
        conda,
        "run",
        "--no-capture-output",
        "--prefix",
        str(prefix),
        "python"
    ]

    # Step 2. Install and verify required dependencies.
    print(
        "[2/4] Install pinned dependencies",
        flush=True
    )

    run(python + [
        "-m",
        "pip",
        "install",
        "-r",
        str(ROOT / "requirements-windows.txt")
    ])

    run(python + [
        "-m",
        "pip",
        "check"
    ])

    # Step 3. Prepare the pretrained AI model checkpoints.
    print(
        "[3/4] Prepare official model checkpoints",
        flush=True
    )

    run(python + [
        str(ROOT / "scripts" / "prepare_inference.py")
    ])

    run(python + [
        str(ROOT / "scripts" / "prepare_structure_assets.py")
    ])

    # Step 4. Verify application and model readiness.
    print(
        "[4/4] Check application readiness",
        flush=True
    )

    run(python + [
        "-c",
        "from server import health; h = health(); print(h); "
        "assert h['floorplan']['final']['status'] == 'ready', "
        "'Final model assets are not ready'"
    ])

    print(
        "Setup complete. Activate roomplanner and run python dev_server.py.",
        flush=True
    )


if __name__ == "__main__":

    try:
        main()

    except (
        OSError,
        RuntimeError,
        ValueError,
        subprocess.CalledProcessError
    ) as exc:

        print(
            f"Setup failed: {exc}",
            file=sys.stderr
        )

        sys.exit(1)