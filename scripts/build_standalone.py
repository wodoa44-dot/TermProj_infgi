"""Package the HTML, real sample assets, CNN weights and runtime without a CDN.

Run after preparing browser assets. End users only open Fieldwork.html or the
published Pages URL; Python/Node are build/development tools, not requirements.
"""
from __future__ import annotations
import base64
import hashlib
import json
import mimetypes
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DIST=ROOT/"dist"

def js(value):
    return json.dumps(value,ensure_ascii=True,separators=(",",":")).replace("</","<\\/")

def main():
    data={f"data/{name}":json.loads((DIST/"data"/name).read_text(encoding="utf-8")) for name in ["dogs.json","floorplans.json","dog_model_comparison.json","browser_dog_evaluation.json"]}
    gallery=json.loads((DIST/"data/browser_dog_gallery.json").read_text(encoding="utf-8"))
    model=json.loads((DIST/"browser-model/model.json").read_text(encoding="utf-8"))
    weights=b"".join((DIST/"browser-model"/p).read_bytes() for group in model["weightsManifest"] for p in group["paths"])
    embedded={"topology":model["modelTopology"],"specs":[w for group in model["weightsManifest"] for w in group["weights"]],"weights":base64.b64encode(weights).decode()}
    regular="window.FIELDWORK_DATA="+js(data)+";window.FIELDWORK_BROWSER_GALLERY="+js(gallery)+";window.FIELDWORK_BROWSER_MODEL="+js(embedded)+";"
    (DIST/"data/bundle.js").write_text(regular,encoding="utf-8")
    images={}
    def inline(value):
        if isinstance(value,list):return [inline(v) for v in value]
        if isinstance(value,dict):return {k:inline(v) for k,v in value.items()}
        if isinstance(value,str) and value.lstrip("/").startswith("data/"):
            path=DIST/value.lstrip("/")
            if path.suffix.lower() in {".png",".jpg",".jpeg",".webp"} and path.is_file():
                if value not in images:images[value]="data:"+(mimetypes.guess_type(path.name)[0] or "image/png")+";base64,"+base64.b64encode(path.read_bytes()).decode()
                return images[value]
        return value
    standalone_data=inline(data);standalone_gallery=inline(gallery)
    # Keep repeated image data once and replace references after parsing.
    image_refs={url:f"__FIELDWORK_IMAGE_{i}__" for i,url in enumerate(images)}
    inline_images={image_refs[url]:uri for url,uri in images.items()}
    def refs(value):
        if isinstance(value,list):return [refs(v) for v in value]
        if isinstance(value,dict):return {k:refs(v) for k,v in value.items()}
        return image_refs.get(value,value) if isinstance(value,str) else value
    bundle="const fieldworkImages="+js(inline_images)+";function fieldworkHydrate(v){if(Array.isArray(v))return v.map(fieldworkHydrate);if(v&&typeof v==='object'){for(const k of Object.keys(v))v[k]=fieldworkHydrate(v[k]);return v;}return typeof v==='string'&&fieldworkImages[v]?fieldworkImages[v]:v;}window.FIELDWORK_DATA=fieldworkHydrate("+js(refs(data))+");window.FIELDWORK_BROWSER_GALLERY=fieldworkHydrate("+js(refs(gallery))+");window.FIELDWORK_BROWSER_MODEL="+js(embedded)+";"
    html=(DIST/"index.html").read_text(encoding="utf-8")
    html=html.replace('<link rel="stylesheet" href="styles.css">',"<style>"+(DIST/"styles.css").read_text(encoding="utf-8")+"</style>")
    def replace_script(match):
        name=match.group(1)
        code=bundle if name=="data/bundle.js" else (DIST/name).read_text(encoding="utf-8")
        # Escape literal closing script tokens in comments/string data.
        return "<script>"+re.sub(r"</script",r"<\\/script",code,flags=re.I)+"</script>"
    html=re.sub(r'<script defer src="([^"]+)"></script>',replace_script,html)
    # Embedded scripts must run after the body exists. Original defer is ignored inline.
    blocks=re.findall(r"<script>.*?</script>",html,flags=re.S)
    html=re.sub(r"<script>.*?</script>","",html,flags=re.S)
    html=html.replace("</body>","\n"+"\n".join(blocks)+"\n</body>")
    import html as html_escape
    license_files=[ROOT/"THIRD_PARTY_NOTICES.md",DIST/"browser-model/APACHE-2.0.txt",DIST/"vendor/polygon-clipping-LICENSE.md",DIST/"vendor/splaytree-LICENSE.md",DIST/"vendor/robust-predicates-UNLICENSE.txt"]
    notices="\n\n".join(p.name+"\n"+p.read_text(encoding="utf-8") for p in license_files if p.exists())
    credits='<details id="standalone-credits" style="margin:24px;max-width:100%;padding:20px;background:white"><summary>Data, source and redistribution notices</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere;font-size:14px">'+html_escape.escape(notices)+'</pre></details>'
    html=html.replace('href="credits.html"','href="#standalone-credits"')
    html=html.replace("</body>",credits+"\n</body>")
    target=ROOT/"Fieldwork.html";target.write_text(html,encoding="utf-8")
    (ROOT/"index.html").write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="0;url=Fieldwork.html"><title>Fieldwork</title></head><body><p><a href="Fieldwork.html">Open Find My Dog and Room Planner</a></p></body></html>',encoding="utf-8")
    (ROOT/".nojekyll").touch()
    evidence={"file":"Fieldwork.html","bytes":target.stat().st_size,"sha256":hashlib.sha256(target.read_bytes()).hexdigest(),"embedded_photos_and_masks":len(images),"external_scripts":False,"embedded_cnn_weights":len(weights),"manual_runtime_downloads":False,"notes":"Official APMS and optional Python inference remain explicit service operations. No authenticated public notices embedded."}
    (ROOT/"docs/standalone_build.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")
    print(json.dumps(evidence,indent=2))

if __name__=="__main__":main()
