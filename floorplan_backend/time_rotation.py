"""Measure full warm baseline and four-view candidate calls on fixed dev inputs."""
from __future__ import annotations

import json
import argparse
from pathlib import Path
import statistics
import time

from .evaluate import sha256_file,_environment
from .inference import load_model,predict_masks
from .rotation_wall import compute_rotation_evidence,decode_rotation

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=ROOT/"docs/conservative_improvement")
    directory=parser.parse_args().directory;data_root=ROOT/"floorplan_backend/data/evaluation"
    selection=json.loads((directory/"selection.json").read_text());profile=selection["profile"]
    records=json.loads((directory/"development_manifest.json").read_text())["samples"]
    load_model();predict_masks(data_root/records[0]["image"],max_side=768)
    samples=[]
    for order,index in enumerate((0,9,19)):
        record=records[index];row={"id":record["id"],"imageSha256":record["image_sha256"]}
        sequence=("baseline","candidate") if order%2==0 else ("candidate","baseline")
        for side in sequence:
            started=time.perf_counter()
            if side=="baseline":result=predict_masks(data_root/record["image"],max_side=768)
            else:
                evidence=compute_rotation_evidence(data_root/record["image"],max_side=768)
                result=decode_rotation(evidence,wall_alpha=profile["wall_alpha"],door_bias=profile["door_bias"])
                del evidence
            row[side+"Seconds"]=time.perf_counter()-started;del result
        row["order"]=sequence;samples.append(row);print(json.dumps(row),flush=True)
    before=statistics.median(s["baselineSeconds"] for s in samples);after=statistics.median(s["candidateSeconds"] for s in samples)
    report={"selectionSha256":sha256_file(directory/"selection.json"),"samples":samples,
        "baselineMedianSeconds":before,"candidateMedianSeconds":after,"medianRatio":after/before,"environment":_environment(),
        "scope":"Three preselected development images (0,9,19), one full prediction call per arm after warmup, alternating serial order. Identical768/CPU4/checkpoint. Candidate includes all four forwards, source/weight binding and decoding. Excludes GT, polygon export, cache I/O and HTTP. Small timing sample, not a general latency guarantee."}
    (directory/"timing.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8",newline="\n")


if __name__=="__main__":main()
