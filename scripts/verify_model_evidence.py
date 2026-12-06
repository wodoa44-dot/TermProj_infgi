"""Verify frozen results and Python-source identity across LF/CRLF checkouts.

Evaluation JSON hashes are exact-byte bindings. Python source hashes describe
the actual original run, some with CRLF. Only Python universal-newline
equivalence is accepted; changed code is rejected. No inference or downloads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def local_file(relative):
    path = (ROOT / str(relative).replace("\\", "/")).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Evidence paths must remain inside the repository")
    return path


def verify():
    directory = ROOT / "docs/model_evaluation"
    read = lambda name: json.loads((directory / name).read_text(encoding="utf-8"))
    selection, build = read("selection.json"), read("analysis_build.json")
    for name, expected in build["reports"].items():
        if digest((directory / name).read_bytes()) != expected:
            raise ValueError(f"Frozen report bytes changed: {name}")
    if digest((ROOT / build["file"]).read_bytes()) != build["sha256"]:
        raise ValueError("Standalone HTML differs from the verified build")
    sources = {}
    for name in ("development_768.json", "development_1024.json", "holdout_selected.json"):
        report = read(name)
        if report["manifestSha256"] != build["reports"]["manifest.json"]:
            raise ValueError(f"Manifest binding differs: {name}")
        if name == "holdout_selected.json" and (report["selectionSha256"] != build["reports"]["selection.json"] or report["frozenDevelopmentSelection"] != selection):
            raise ValueError("Holdout decision binding differs")
        for relative, expected in report["sourceSha256"].items():
            path = local_file(relative)
            if path.suffix != ".py":
                raise ValueError("Only Python source may use newline equivalence")
            raw = path.read_bytes()
            canonical = raw.replace(b"\r\n", b"\n")
            variants = {"exact": digest(raw), "LF": digest(canonical),
                        "CRLF": digest(canonical.replace(b"\n", b"\r\n"))}
            matches = [kind for kind, value in variants.items() if value == expected]
            if not matches:
                raise ValueError(f"Recorded Python code differs beyond line endings: {relative}")
            record = {"recordedRawSha256": expected, "canonicalLfSha256": digest(canonical),
                      "matchedRepresentation": matches[0],
                      "lineEndingNote": "Only LF/CRLF conversion; no token or model-weight change"}
            key = path.relative_to(ROOT).as_posix()
            if key in sources and sources[key]["recordedRawSha256"] != expected:
                raise ValueError("Evaluation runs used different source bytes")
            sources[key] = record
    for reference in selection["development_reports"]:
        if digest((directory / reference["path"]).read_bytes()) != reference["sha256"]:
            raise ValueError("Frozen development reference differs")
    return {"scope": "Frozen JSON/HTML byte hashes and Python-source identity with universal-newline equivalence; no new inference.",
            "frozenReportsVerified": list(build["reports"]), "standaloneHtmlVerified": True,
            "sources": sources}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-report", type=Path)
    args = parser.parse_args()
    report = verify()
    if args.write_report:
        args.write_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"PASS: {len(report['frozenReportsVerified'])} frozen JSON files, standalone HTML and {len(report['sources'])} Python sources")


if __name__ == "__main__":
    main()
