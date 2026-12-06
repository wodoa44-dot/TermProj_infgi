"""Check refreshed actual demo layouts with the existing independent oracle.

Generate the input with node scripts/validate_layouts.cjs followed by the
explicit JSON output path. This does not overwrite historical layout records.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=ROOT/"docs/conservative_improvement")
    directory=parser.parse_args().directory
    source=directory/"layouts.json"
    cases=json.loads(source.read_text())["cases"]
    assess=runpy.run_path(str(ROOT/"tests/test_layout_shapely.py"))["assess"]
    results=[assess(case) for case in cases]
    alternatives=[a for case in results for a in case["alternatives"]]
    if len(cases)!=4 or any(len(case["alternatives"])==0 for case in results):
        raise ValueError("Expected layouts on all three actual predictions plus the synthetic reference")
    if any(not a["hard_constraints_valid"] or a["continuous_clearance_route_violations"] for a in alternatives):
        raise ValueError("Independent geometry or continuous walking-corridor check failed")
    report={"layoutsSha256":hashlib.sha256(source.read_bytes()).hexdigest(),"cases":results,
        "alternativeCount":len(alternatives),"scope":"Actual refreshed CNN polygons plus a labeled synthetic reference. Image width10m on actual plans is an assumed test calibration, not measured truth. Exact-polygon oracle checks conditional furniture/corridor feasibility, not recognition accuracy."}
    (directory/"layout_oracle.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8",newline="\n")
    print("PASS: independent polygon and continuous route checks for "+str(len(alternatives))+" refreshed layouts")


if __name__=="__main__":main()
