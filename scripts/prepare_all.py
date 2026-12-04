"""Download official assets, run pretrained inference, and export the Room Planner samples.

Run from any directory with the project's Python environment. Network requests
and model execution are explicit; --export-only copies existing real results.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB_DATA = ROOT / "dist" / "data"


def run_module(module: str, *arguments: str) -> None:
    """Keep subprocesses in this interpreter and fail at the first bad stage."""
    command = [sys.executable, "-m", module, *arguments]
    print(f"Running {module} {' '.join(arguments)}", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def export_floorplans() -> None:
    """Preserve original images, model masks, overlays, and evaluation evidence."""
    source = ROOT / "floorplan_backend" / "artifacts"
    if not (source / "floorplan.json").is_file():
        raise FileNotFoundError("Run floorplan preparation before --export-only.")
    destination = WEB_DATA / "floorplan"
    destination.mkdir(parents=True, exist_ok=True)
    for filename in source.glob("*.png"):
        shutil.copy2(filename, destination / filename.name)
    shutil.copy2(source / "floorplan.json", WEB_DATA / "floorplans.json")
    shutil.copy2(source / "evaluation.json", WEB_DATA / "floorplan_evaluation.json")
    shutil.copy2(source / "provenance.json", WEB_DATA / "floorplan_provenance.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["floorplan"], default="floorplan")
    parser.add_argument("--skip-download", action="store_true",
                        help="Use already downloaded assets, but rerun model inference.")
    parser.add_argument("--export-only", action="store_true",
                        help="Copy existing measured artifacts without downloading or inference.")
    arguments = parser.parse_args()
    WEB_DATA.mkdir(parents=True, exist_ok=True)

    if arguments.only == "floorplan":
        if not arguments.export_only:
            if not arguments.skip_download:
                run_module("floorplan_backend.download_assets", "--samples", "3")
            run_module("floorplan_backend.build_demo", "--max-side", "768", "--count", "3")
        export_floorplans()

    print(f"Real demo artifacts are ready in {WEB_DATA}", flush=True)
    print("Start the local application with: python dev_server.py", flush=True)


if __name__ == "__main__":
    main()
