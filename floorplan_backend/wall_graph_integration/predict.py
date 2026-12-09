"""Fresh image-to-wall-graph inference, using the unchanged learned point model."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from .decoder import reconstruct,line_mask
from .study import ROOT,WORK,STUDY,read,write,sha,protocol,make,reference_decode
from ..gate_learning.cache import acquire,to_device


def predict(image_path,device="cpu"):
    protocol();selection=read(STUDY/"selection.json")
    if selection["protocolSha256"]!=sha(STUDY/"protocol.json"):raise ValueError("Changed integration protocol")
    if selection["searchSha256"]!=sha(STUDY/"validation_search.json"):raise ValueError("Changed validation search")
    model=make(device).eval();cache=acquire(image_path,device)
    with torch.inference_mode():output=model(to_device(cache,device))
    image=Image.open(image_path).convert("RGB")
    reference=reference_decode(cache,output,image)
    result,graph_input=reconstruct(cache,output,image,selection["selected"]["profile"],reference=reference)
    return cache,output,result,graph_input,reference


def graph_svg(graph):
    """Export actual graph geometry; strokes are centerlines, not physical wall widths."""
    size=graph["workSize"]
    elements=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 '+str(size["width"])+' '+str(size["height"])+'">',
       '<title>Point-conditioned wall graph in work-image pixels</title>',
       '<g stroke="#0c67d3" stroke-width="1.5" fill="none">']
    for edge in graph["edges"]:
        (x1,y1),(x2,y2)=edge["points"]
        elements.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"/>')
    elements.append('</g><g fill="#e46715">')
    for node in graph["nodes"]:
        x,y=node["point"];elements.append(f'<circle cx="{x}" cy="{y}" r="2"/>')
    elements.append("</g></svg>")
    return "\n".join(elements)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",default="cpu");args=parser.parse_args()
    output_path=args.output.resolve()
    if not output_path.is_relative_to(WORK.resolve()):parser.error("Keep outputs below the isolated AIDC project parent")
    if output_path.suffix.lower()!=".npz":parser.error("Use an .npz output path")
    graph_path=output_path.with_suffix(".graph.json");svg_path=output_path.with_suffix(".graph.svg")
    if any(p.exists() for p in [output_path,graph_path,svg_path]):parser.error("Preserve existing outputs")
    cache,output,result,graph_input,reference=predict(args.image,args.device)
    output_path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output_path,rooms=result["room_mask"],icons=result["icon_mask"],graphRaster=line_mask(result["graph"]),
       pointProbability=output["junctionLogits"].sigmoid()[0,0].detach().cpu().numpy(),
       graphInputProbability=graph_input["junctionLogits"].sigmoid().amax(1)[0].detach().cpu().numpy())
    write(graph_path,{"imageSha256":sha(args.image),"selectionSha256":sha(STUDY/"selection.json"),"graph":result["graph"]})
    svg_path.write_text(graph_svg(result["graph"]))
    print({"output":str(output_path),"graphJson":str(graph_path),"graphSvg":str(svg_path),
        "nodes":len(result["graph"]["nodes"]),"edges":len(result["graph"]["edges"]),
        "newHeatmapUsedByWallDecoder":True,"changedRoomPixels":int(np.count_nonzero(result["room_mask"]!=reference["room_mask"]))})


if __name__=="__main__":main()
