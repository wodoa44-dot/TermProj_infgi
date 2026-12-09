"""Restore original3 SVG point truth; accept only identical scans and masks."""
import io
import zipfile
import zlib
import numpy as np
import httpx
from PIL import Image
from ..gate_learning.data import ROOT,WORK,read,write,sha
from ..adaptation_v2.source_data import VerifiedRangeReader,member_for,parse_labels,ARCHIVE_URL
from .study import STUDY,utc

DATA=WORK/"data/junction_repair_demos"


def run():
    rows=[]
    with httpx.Client(timeout=60,follow_redirects=True) as client:
        reader=VerifiedRangeReader(client)
        with zipfile.ZipFile(reader) as archive:
            for sample in read(ROOT/"dist/data/floorplans.json")["samples"]:
                folder=sample["provenance"]["officialFolder"]
                svg_info=member_for(archive,folder,"model.svg")
                image_info=member_for(archive,folder,"F1_scaled.png")
                output=DATA/sample["id"];output.mkdir(parents=True,exist_ok=True)
                svg=output/"model.svg"
                payload=archive.read(svg_info)
                if svg.exists() and svg.read_bytes()!=payload:raise ValueError("Preserve changed SVG")
                if not svg.exists():svg.write_bytes(payload)
                png=archive.read(image_info)
                with Image.open(io.BytesIO(png)) as source:
                    actual=np.asarray(source.convert("RGB"));size=source.size
                input_path=ROOT/"dist"/sample["image"]
                with Image.open(input_path) as source:
                    existing=np.asarray(source.convert("RGB"))
                if not np.array_equal(actual,existing):raise ValueError("Original3 scan pixels differ from official archive")
                masks,points=parse_labels(svg,size)
                expected_rooms=np.asarray(Image.open(ROOT/"dist/data/floorplan"/(sample["id"]+"_gt_rooms.png")))
                expected_icons=np.asarray(Image.open(ROOT/"dist/data/floorplan"/(sample["id"]+"_gt_icons.png")))
                if not np.array_equal(masks[0],expected_rooms) or not np.array_equal(masks[1],expected_icons):
                    raise ValueError("Original3 SVG masks differ from preserved ground truth")
                labels=output/"labels.npz"
                if not labels.exists():np.savez_compressed(labels,rooms=masks[0],icons=masks[1],points=np.asarray(points,np.float32).reshape(-1,3))
                row={"id":sample["id"],"imageSize":list(size),"imageSha256":sha(input_path),
                     "labels":str(labels.relative_to(WORK)),"labelsSha256":sha(labels),
                     "svg":str(svg.relative_to(WORK)),"svgSha256":sha(svg),
                     "officialFolder":folder,"officialImageMember":image_info.filename,
                     "officialSvgMember":svg_info.filename,"svgCrc32":svg_info.CRC,
                     "officialScanPixelsIdentical":True,"preservedMasksIdentical":True,
                     "pointCount":len(points)}
                rows.append(row);print(row,flush=True)
        record={"restoredAtUtc":utc(),"archiveUrl":ARCHIVE_URL,"sourceSha256":sha(__file__),
                "scope":"Previously observed original3 diagnostic scans only; no training/selection use.",
                "transferredBytes":reader.transferred,"rows":rows}
    write(STUDY/"demo_truth_manifest.json",record)
    return record


if __name__=="__main__":
    run()
