"""Reproduce the vendored browser encoder from its documented public source.

End users never run this developer script. Model/runtime files are committed.
Run after npm install --prefix .cache/browser-tools @tensorflow/tfjs@4.22.0.
"""
from __future__ import annotations
import hashlib
import json
import shutil
import urllib.request
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_URL = "https://storage.googleapis.com/tfjs-models/tfjs/mobilenet_v1_0.25_224/model.json"


def fetch(url, limit=4_000_000):
    with urllib.request.urlopen(url, timeout=30) as response:
        data = response.read(limit+1)
    if len(data)>limit:
        raise RuntimeError("Browser asset exceeded expected size")
    return data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--use-existing",action="store_true",help="Generate hashes from already downloaded official assets without network")
    args=parser.parse_args()
    folder=ROOT/"dist"/"browser-model"
    folder.mkdir(parents=True,exist_ok=True)
    raw=(folder/"model.json").read_bytes() if args.use_existing else fetch(MODEL_URL)
    (folder/"model.json").write_bytes(raw)
    manifest=json.loads(raw)
    files=[{"path":"model.json","source":MODEL_URL,"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw)}]
    for group in manifest["weightsManifest"]:
        for name in group["paths"]:
            if Path(name).name != name:
                raise RuntimeError("Unexpected model shard path")
            source=MODEL_URL.rsplit("/",1)[0]+"/"+name
            data=(folder/name).read_bytes() if args.use_existing else fetch(source)
            (folder/name).write_bytes(data)
            files.append({"path":name,"source":source,"sha256":hashlib.sha256(data).hexdigest(),"bytes":len(data)})
    vendor=ROOT/"dist"/"vendor"
    vendor.mkdir(parents=True,exist_ok=True)
    runtime=ROOT/".cache/browser-tools/node_modules/@tensorflow/tfjs/dist/tf.min.js"
    shutil.copy2(runtime,vendor/"tf.min.js")
    if not args.use_existing:
        (folder/"APACHE-2.0.txt").write_bytes(fetch("https://raw.githubusercontent.com/tensorflow/tfjs-models/master/LICENSE"))
    provenance={"model":"Google/Keras MobileNetV1 alpha0.25 ImageNet224",
        "source":MODEL_URL,"architecture_source":"https://github.com/tensorflow/tfjs-models/tree/master/mobilenet",
        "runtime":{"name":"@tensorflow/tfjs","version":"4.22.0","source":"https://www.npmjs.com/package/@tensorflow/tfjs/v/4.22.0",
                   "sha256":hashlib.sha256(runtime.read_bytes()).hexdigest(),"license":"Apache-2.0; original license header retained"},
        "license_source":"https://github.com/tensorflow/tfjs-models/blob/master/LICENSE",
        "rights_note":"Google's public TFJS model checkpoint is bundled unchanged. TensorFlow.js models/source use Apache-2.0. ImageNet images are not redistributed with these weights; no dog-identity training is claimed.",
        "changes":"Model files and runtime copied byte for byte. Application derives L2-normalized256-D average-pool features; no fine-tuning.",
        "files":files}
    (folder/"provenance.json").write_text(json.dumps(provenance,indent=2),encoding="utf-8")
    print(f"Vendored {len(files)} model files; {sum(x['bytes'] for x in files):,} bytes")


if __name__=="__main__":
    main()
