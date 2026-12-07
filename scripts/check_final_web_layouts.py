"""Independently check placement on all three final browser plan geometries.

Reuse known requests at their explicitly ASSUMED 10 m image-width scale, with
unknown CNN hinges. This is an integration smoke check, not an unseen accuracy
benchmark or a re-run of the historical 135-call placement comparison.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.operation_oracle import OperationOracle, prepare_reference


def main(manifest_path=None, output=None, prefix="final"):
    manifest_path = manifest_path or ROOT / "dist/data/final_samples.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    old = json.loads((ROOT / "docs/operation_space_improvement/cases.json").read_text(encoding="utf-8"))
    known = [case for case in old["cases"] if case["kind"].startswith("known_model")]
    cases = []
    for source, sample in zip(known, data["samples"]):
        case = deepcopy(source)
        case["id"] = prefix + "-" + sample["id"]
        case["plan"] = {name: deepcopy(sample[name]) for name in ("imageSize", "rooms", "walls", "doors", "windows", "fixtures")}
        # Match the UI's stable identifiers; polygon coordinates stay untouched.
        reserved = {door["id"] for door in case["plan"]["doors"] if isinstance(door.get("id"), str) and door["id"].strip()}
        seen = set()
        for index, door in enumerate(case["plan"]["doors"]):
            value = door.get("id")
            if not isinstance(value, str) or not value.strip() or value in seen:
                base, suffix = "door-" + str(index + 1), 0
                value = base
                while value in reserved or value in seen:
                    suffix += 1
                    value = base + "-" + str(suffix)
            door["id"] = value
            seen.add(value)
        case["reference"] = prepare_reference(case)
        cases.append(case)
    runner = r'''
const fs=require('node:fs'),crypto=require('node:crypto'),path=require('node:path');
const {callWorker}=require('./scripts/compare_arrangements.cjs');
const cases=JSON.parse(fs.readFileSync(0,'utf8')),file=path.resolve('dist/optimizer.js');
const digest=crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
(async()=>{const rows=[];for(const c of cases){const run=await callWorker(file,digest,{plan:c.plan,furniture:c.furniture,ppm:c.calibration.pixelsPerMeter,options:{seed:2039,restarts:18,walkwayM:.5,candidateMode:'architectural'}});rows.push({id:c.id,...run});}process.stdout.write(JSON.stringify(rows));})().catch(error=>{console.error(error);process.exitCode=1;});
'''
    process = subprocess.run(["node", "-e", runner], input=json.dumps(cases), cwd=ROOT,
                             capture_output=True, text=True, encoding="utf-8", check=True)
    runs = json.loads(process.stdout)
    results = []
    for case, run in zip(cases, runs):
        if not run["ok"]:
            raise RuntimeError(run.get("error", "Optimizer did not return"))
        oracle = OperationOracle(case)
        alternatives = []
        for alternative in run["result"]["alternatives"]:
            check = oracle.assess(alternative)
            alternatives.append({"objective": alternative["objective"], "requested": len(case["furniture"]),
                                 "placed": len(alternative["items"]), "operationallyFeasible": check["operationallyFeasible"],
                                 "servedFronts": check["servedFronts"], "geometryErrors": check["geometryErrors"],
                                 "swingErrors": check["swingErrors"], "frontErrors": check["frontErrors"],
                                 "routeErrors": check["routeErrors"], "doorTasksPreserved": check["doorTasksPreserved"]})
        row = {"id": case["id"], "seed": 2039, "calibration": case["calibration"],
               "unreviewedDoorCount": len(case["plan"]["doors"]), "alternatives": alternatives,
               "optimizerMilliseconds": run["runtimeMs"], "unplaced": run["result"].get("unplaced", [])}
        results.append(row)
        print(json.dumps(row), flush=True)
    report = {"schemaVersion": 1, "scope": __doc__.strip(),
              "finalSamplesSha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              "optimizerSha256": hashlib.sha256((ROOT / "dist/optimizer.js").read_bytes()).hexdigest(),
              "requests": sum(len(case["furniture"]) for case in cases), "cases": results,
              "returnedAlternatives": sum(len(row["alternatives"]) for row in results),
              "independentlyOperationalAlternatives": sum(check["operationallyFeasible"] for row in results for check in row["alternatives"])}
    destination = output or ROOT / ".cache/final-web-layout-check.json"
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    if report["returnedAlternatives"] != report["independentlyOperationalAlternatives"]:
        raise ValueError("An independently invalid final-plan arrangement was returned; inspect the retained report")


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--prefix",default="final")
    args=parser.parse_args()
    main(args.manifest,args.output,args.prefix)
