"""Embed Room Planner, real sample geometry/images and local libraries in one HTML.

Developer packaging only. Users open RoomPlanner.html without installing
packages or downloading models. New-image neural analysis is an explicit
optional Python service; this file does not claim browser CubiCasa inference.
"""
from __future__ import annotations
import argparse
import base64
import hashlib
import html as html_escape
import json
import mimetypes
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
DIST=ROOT/"dist"

def js(value):
    return json.dumps(value,ensure_ascii=True,separators=(",",":")).replace("</","<\\/")

def main(profile="final"):
    data={"data/floorplans.json":json.loads((DIST/"data/floorplans.json").read_text(encoding="utf-8")),
          "data/final_samples.json":json.loads((DIST/"data/final_samples.json").read_text(encoding="utf-8"))}
    if (DIST/"data/learned_samples.json").is_file():
        data["data/learned_samples.json"]=json.loads((DIST/"data/learned_samples.json").read_text(encoding="utf-8"))
    if (DIST/"data/adapted_samples.json").is_file():
        data["data/adapted_samples.json"]=json.loads((DIST/"data/adapted_samples.json").read_text(encoding="utf-8"))
    active_key={"final":"data/final_samples.json","learned":"data/learned_samples.json","adapted":"data/adapted_samples.json"}[profile]
    structure_path=DIST/"data/structure_samples.json"
    if structure_path.is_file():data["data/structure_samples.json"]=json.loads(structure_path.read_text(encoding="utf-8"))
    topology_path=DIST/"data/topology_samples.json"
    if topology_path.is_file():data["data/topology_samples.json"]=json.loads(topology_path.read_text(encoding="utf-8"))
    fragment_path=DIST/"data/fragment_samples.json"
    if fragment_path.is_file():data["data/fragment_samples.json"]=json.loads(fragment_path.read_text(encoding="utf-8"))
    (DIST/"data/bundle.js").write_text("window.FIELDWORK_DATA="+js(data)+";",encoding="utf-8",newline="\n")
    images={}
    def inline(value):
        if isinstance(value,list):return [inline(item) for item in value]
        if isinstance(value,dict):return {key:inline(item) for key,item in value.items()}
        if isinstance(value,str) and value.lstrip("/").startswith("data/"):
            path=DIST/value.lstrip("/")
            if path.suffix.lower() in {".png",".jpg",".jpeg",".webp"} and path.is_file():
                if value not in images:images[value]="data:"+(mimetypes.guess_type(path.name)[0] or "image/png")+";base64,"+base64.b64encode(path.read_bytes()).decode()
                return images[value]
        return value
    inline(data)
    refs={url:f"__ROOM_IMAGE_{index}__" for index,url in enumerate(images)}
    def reference(value):
        if isinstance(value,list):return [reference(item) for item in value]
        if isinstance(value,dict):return {key:reference(item) for key,item in value.items()}
        return refs.get(value,value) if isinstance(value,str) else value
    bundle="const roomImages="+js({refs[url]:uri for url,uri in images.items()})+";function hydrateRooms(v){if(Array.isArray(v))return v.map(hydrateRooms);if(v&&typeof v==='object'){for(const k of Object.keys(v))v[k]=hydrateRooms(v[k]);return v;}return typeof v==='string'&&roomImages[v]?roomImages[v]:v;}window.FIELDWORK_DATA=hydrateRooms("+js(reference(data))+");"
    page=(DIST/"index.html").read_text(encoding="utf-8")
    page=page.replace("<title>Room Planner</title>","<title>Room Planner · "+({"final":"Reference","learned":"Trained Preview","adapted":"Native-data Preview"}[profile])+"</title>")
    page=page.replace('<link rel="stylesheet" href="styles.css">',"<style>"+(DIST/"styles.css").read_text(encoding="utf-8")+"</style>")
    def embed_script(match):
        name=match.group(1)
        code=bundle if name=="data/bundle.js" else (DIST/name).read_text(encoding="utf-8")
        if name=="release-profile.js" and profile in ("learned","adapted"):
            code="window.ROOM_PLANNER_RELEASE="+js({"manifest":active_key,"modelProfile":"adapted" if profile=="adapted" else "learned_joint","label":"Native-data adaptation preview" if profile=="adapted" else "Trained pilot preview","modelId":data[active_key]["model"]["finalModelId"]})+";"
        return "<script>"+re.sub(r"</script",r"<\\/script",code,flags=re.I)+"</script>"
    page=re.sub(r'<script defer src="([^"]+)"></script>',embed_script,page)
    scripts=re.findall(r"<script>.*?</script>",page,flags=re.S)
    page=re.sub(r"<script>.*?</script>","",page,flags=re.S)
    licenses=[ROOT/"THIRD_PARTY_NOTICES.md",DIST/"vendor/polygon-clipping-LICENSE.md",DIST/"vendor/splaytree-LICENSE.md",DIST/"vendor/robust-predicates-UNLICENSE.txt",DIST/"vendor/APACHE-2.0.txt"]
    notices="\n\n".join(path.name+"\n"+path.read_text(encoding="utf-8") for path in licenses)
    credits='<details id="standalone-credits" style="margin:24px;padding:20px;background:white"><summary>Data, source and redistribution notices</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere;font-size:14px">'+html_escape.escape(notices)+'</pre></details>'
    page=page.replace('href="credits.html"','href="#standalone-credits"')
    page=page.replace("</body>","\n"+"\n".join(scripts)+credits+"\n</body>")
    output=ROOT/{"final":"RoomPlanner.html","learned":"RoomPlannerLearned.html","adapted":"RoomPlannerAdapted.html"}[profile]
    output.write_text(page,encoding="utf-8",newline="\n")
    launcher='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="0;url=RoomPlanner.html"><title>Room Planner</title></head><body><p><a href="RoomPlanner.html">Open Room Planner</a></p></body></html>\n'
    if profile=="final":
        for filename in ["index.html","Fieldwork.html"]:(ROOT/filename).write_text(launcher,encoding="utf-8",newline="\n")
    (ROOT/".nojekyll").touch()
    evidence={"file":output.name,"bytes":output.stat().st_size,"sha256":hashlib.sha256(output.read_bytes()).hexdigest(),"embedded_photos_and_masks":len(images),"inline_scripts":len(scripts),"external_scripts":False,"manual_runtime_downloads":False,"activeModelId":data[active_key]["model"]["finalModelId"],"activeSampleCount":len(data[active_key]["samples"]),"notes":"Active profile: "+profile+". Actual model predictions and browser assets embedded; new-image neural inference requires an optional prepared service. Layout search runs locally and requires explicit user application."}
    (ROOT/{"final":"docs/standalone_build.json","learned":"docs/learned_standalone_build.json","adapted":"docs/adaptation_v2/standalone_build.json"}[profile]).write_text(json.dumps(evidence,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps(evidence,indent=2))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",choices=("final","learned","adapted"),default="final")
    main(parser.parse_args().profile)
