"""Package the actual graph-driven planner without changing historical releases."""
import base64,html,json,re
from pathlib import Path
from floorplan_backend.graph_planner_integration.benchmark import verify
from floorplan_backend.graph_planner_integration.samples import STUDY,DEST
from floorplan_backend.wall_graph_integration.study import ROOT,read,write,sha,utc

DIST=ROOT/"dist"


def encoded(value):
    return json.dumps(value,separators=(",",":"),ensure_ascii=True,allow_nan=False).replace("</","<\\/")


def build():
    verify();manifest=read(DEST);cases=read(STUDY/"cases.json")
    demo={"cases":[{"id":c["id"],"pixelsPerMeter":c["calibration"]["pixelsPerMeter"],
        "scaleStatus":c["calibration"]["status"],"furniture":c["furniture"]} for c in cases["real3"]]}
    write(DIST/"data/graph_planner_demo.json",demo)
    data={"data/graph_samples.json":manifest,"data/graph_planner_demo.json":demo,
        **{k:{"samples":[]} for k in ["data/structure_samples.json","data/topology_samples.json","data/fragment_samples.json"]}}
    images={}
    def inline(value):
        if isinstance(value,list):return [inline(v) for v in value]
        if isinstance(value,dict):return {k:inline(v) for k,v in value.items()}
        if isinstance(value,str) and value.startswith("data/") and Path(value).suffix.lower() in [".png",".jpg",".jpeg",".webp"]:
            path=DIST/value
            if path.is_file():
                if value not in images:images[value]="data:image/"+("jpeg" if path.suffix.lower() in [".jpg",".jpeg"] else path.suffix[1:])+";base64,"+base64.b64encode(path.read_bytes()).decode()
                return images[value]
        return value
    # Image URI hydration is shared across the three active-version geometries.
    data=inline(data)
    source=(DIST/"index.html").read_text()
    source=source.replace("<title>Room Planner</title>","<title>Room Planner · Refined wall graph</title>")
    extra_css=".graph-geometry-controls{border:2px solid #9bbde0;margin:0 0 18px}.graph-geometry-controls h2{margin:10px 0}.graph-geometry-controls select{max-width:100%}.graph-geometry-controls details{padding:12px;background:#f1f6fc;border-radius:8px}#graph-search-seed{max-width:180px}"
    source=source.replace('<link rel="stylesheet" href="styles.css">',"<style>"+(DIST/"styles.css").read_text()+"\n"+extra_css+"</style>")
    sources={};transforms={}
    def script(match):
        name=match.group(1)
        if name=="release-profile.js":
            code="window.ROOM_PLANNER_RELEASE="+encoded({"manifest":"data/graph_samples.json","modelProfile":"graph",
                "label":"Refined graph planning","modelId":manifest["release"]["modelId"]})+";"
        elif name=="data/bundle.js":code="window.FIELDWORK_DATA="+encoded(data)+";"
        else:
            code=(DIST/name).read_text();sources[name]=sha(DIST/name)
            if name=="app.js":
                old='const LAYOUT_STORAGE_KEY = "fieldwork-room-layout-v1";'
                if code.count(old)!=1:raise ValueError("Storage-key anchor changed")
                code=code.replace(old,'const LAYOUT_STORAGE_KEY = "fieldwork-room-layout-graph-v1";')
                transforms[name]="Only the saved-layout key changes, protecting earlier planner saves."
        return "<script>"+re.sub("</script","<\\\\/script",code,flags=re.I)+"</script>"
    source=re.sub(r'<script defer src="([^"]+)"></script>',script,source)
    scripts=re.findall(r"<script>.*?</script>",source,re.S);source=re.sub(r"<script>.*?</script>","",source,flags=re.S)
    extra=(DIST/"graph-planner-ui.js").read_text();scripts.append("<script>"+extra.replace("</script","<\\/script")+"</script>")
    source=source.replace('href="credits.html"','href="#standalone-credits"')
    notices="\n\n".join(p.name+"\n"+p.read_text() for p in [ROOT/"THIRD_PARTY_NOTICES.md",
        DIST/"vendor/polygon-clipping-LICENSE.md",DIST/"vendor/splaytree-LICENSE.md",
        DIST/"vendor/robust-predicates-UNLICENSE.txt",DIST/"vendor/APACHE-2.0.txt"])
    credits='<details id="standalone-credits" style="margin:24px;padding:20px;background:white"><summary>Data, model and browser-library notices</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+html.escape(notices)+'</pre></details>'
    source=source.replace("</body>","\n"+"\n".join(scripts)+credits+"</body>")
    output=ROOT/"RoomPlannerGraph.html";output.write_text(source)
    record={"builtAtUtc":utc(),"html":output.name,"bytes":output.stat().st_size,"htmlSha256":sha(output),
        "samplesSha256":sha(DEST),"sourceScriptsSha256":sources,"additionalUiSha256":sha(DIST/"graph-planner-ui.js"),
        "builderSha256":sha(__file__),"scriptTransforms":transforms,"embeddedImages":len(images),
        "inlineScripts":len(scripts),"activeSamples":3,"activeGeometryVersions":3,
        "layoutSearchRunsInBrowser":True,"browserNeuralInference":False,"sampleRuntimeDownloads":0,
        "preservedFiles":len(verify()["preserved"]),"storageKey":"fieldwork-room-layout-graph-v1"}
    write(STUDY/"standalone_build.json",record);print(record,flush=True)


if __name__=="__main__":build()
