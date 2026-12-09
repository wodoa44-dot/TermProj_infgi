"""Feed learned binary junction confidence into typed wall graph reconstruction."""
from copy import deepcopy
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from ..gate_learning.cache import apply_prediction,final_decode
from ..structure_decoder import line_samples,pixel_values


def typed_projection(typed_prior,binary_logits):
    """Preserve pretrained orientation offsets; replace the binary maximum."""
    if typed_prior.shape[1]!=13 or binary_logits.shape[1]!=1:
        raise ValueError("Expected13 typed priors and one binary confidence channel")
    if typed_prior.shape[-2:]!=binary_logits.shape[-2:]:
        raise ValueError("Junction grids must agree")
    typed_prior=typed_prior.to(device=binary_logits.device,dtype=binary_logits.dtype)
    return typed_prior+(binary_logits-typed_prior.amax(1,keepdim=True))


def graph_prediction(cache,output,profile,source="refined"):
    """Change actual decoder input, leaving both neural output tensors intact."""
    old=output["geometryJunctionLogits"]
    confidence=output["junctionLogits"]
    if source=="official":confidence=cache["baseJunctionLogits"].amax(1,keepdim=True)
    elif source=="zero":confidence=torch.full_like(confidence,-20.)
    elif source=="shifted":
        confidence=torch.roll(confidence,shifts=confidence.shape[-1]//4,dims=-1)
    elif source!="refined":raise ValueError("Unknown graph-input source")
    confidence=confidence.to(device=old.device,dtype=old.dtype)
    typed=typed_projection(cache["baseJunctionLogits"],confidence)
    alpha=profile["alpha"]
    blended=old if alpha==0 else typed if alpha==1 else old+alpha*(typed-old)
    if profile["scope"]=="wall":
        near=F.max_pool2d((output["wallLogits"]>0).to(blended.dtype),7,stride=1,padding=3)>0
        blended=torch.where(near,blended,old)
    elif profile["scope"]!="all":raise ValueError("Unknown junction region")
    return {"wallLogits":output["wallLogits"],"junctionLogits":blended}


def guarded_labels(reference,candidate,icons,wall_logits,image,guard):
    """Allow only declared image/confidence-supported changes; never inspect truth."""
    if guard=="none":return candidate.copy(),{"accepted":int(np.count_nonzero(candidate!=reference)),"rejected":0}
    if guard not in ("ink_confidence","add_only"):raise ValueError("Unknown wall edit guard")
    height,width=reference.shape
    probability=wall_logits.detach().sigmoid().cpu().numpy()[0,0]
    nearby=cv2.dilate(probability,np.ones((3,3),np.uint8))
    nearby=cv2.resize(nearby,(width,height),interpolation=cv2.INTER_NEAREST_EXACT)
    probability=cv2.resize(probability,(width,height),interpolation=cv2.INTER_NEAREST_EXACT)
    gray=cv2.cvtColor(np.asarray(image.convert("RGB")),cv2.COLOR_RGB2GRAY)
    ink=cv2.dilate((gray<200).astype("uint8"),np.ones((3,3),np.uint8)).astype(bool)
    protected=np.isin(icons,(1,2))|(reference==8)
    added=(candidate==2)&(reference!=2)
    removed=(reference==2)&(candidate!=2)
    accept_add=added&(nearby>=.6)&ink&~protected
    accept_remove=removed&(probability<=.35)&(gray>=220)&~protected if guard=="ink_confidence" else np.zeros_like(removed)
    accept=accept_add|accept_remove
    result=reference.copy();result[accept]=candidate[accept]
    return result,{"accepted":int(accept.sum()),"acceptedAdd":int(accept_add.sum()),
                  "acceptedRemove":int(accept_remove.sum()),"rejected":int((added|removed).sum()-accept.sum())}


def vector_graph(raw_graph,rooms,icons):
    """Clip decoded edges to final wall support and split at protected openings."""
    height,width=raw_graph["workSize"]["height"],raw_graph["workSize"]["width"]
    wall=cv2.resize(np.isin(rooms,(2,8)).astype("uint8"),(width,height),interpolation=cv2.INTER_NEAREST_EXACT)
    opening=cv2.resize(np.isin(icons,(1,2)).astype("uint8"),(width,height),interpolation=cv2.INTER_NEAREST_EXACT)
    opening=cv2.dilate(opening,np.ones((3,3),np.uint8)).astype(bool)
    support=cv2.dilate(wall,np.ones((3,3),np.uint8)).astype(bool)
    distance=cv2.distanceTransform(wall,cv2.DIST_L2,5)
    nodes=[];edges=[];lookup={};seen=set()
    def node(point):
        key=tuple(np.round(point,1).tolist())
        if key not in lookup:
            lookup[key]=len(nodes);nodes.append({"id":len(nodes),"point":list(key),"degree":0})
        return lookup[key]
    clipped=0
    for line in raw_graph["lines"]:
        samples=line_samples(line["points"])
        valid=pixel_values(support,samples)&~pixel_values(opening,samples)
        indices=np.flatnonzero(valid)
        runs=np.split(indices,np.flatnonzero(np.diff(indices)>1)+1) if len(indices) else []
        for run in runs:
            if len(run)<3:continue
            points=np.round(samples[[run[0],run[-1]]],1)
            points[:,0]=np.clip(points[:,0],0,width-1);points[:,1]=np.clip(points[:,1],0,height-1)
            if np.linalg.norm(points[1]-points[0])<2:continue
            # Independently check the exact integer raster exported to clients.
            ends=np.rint(points).astype(int)
            left,top=ends.min(0);right,bottom=ends.max(0)
            stroke=np.zeros((bottom-top+1,right-left+1),np.uint8)
            cv2.line(stroke,tuple(ends[0]-[left,top]),tuple(ends[1]-[left,top]),1,1)
            if np.any(stroke.astype(bool)&(opening[top:bottom+1,left:right+1]|~support[top:bottom+1,left:right+1])):continue
            first,last=node(points[0]),node(points[1])
            key=tuple(sorted((first,last)))
            if first==last or key in seen:continue
            seen.add(key);nodes[first]["degree"]+=1;nodes[last]["degree"]+=1
            thickness=max(1.,2*float(np.median(pixel_values(distance,samples[run])))-1)
            edges.append({"id":len(edges),"first":first,"last":last,"points":[nodes[first]["point"],nodes[last]["point"]],
                "score":line["score"],"source":line["source"],"widthWorkPixels":thickness})
        clipped+=int(not valid.all())
    return {"nodes":nodes,"edges":edges,"lines":[{k:v for k,v in edge.items() if k not in ("id","first","last")} for edge in edges],
            "clippedCandidateLines":clipped,"workSize":{"width":width,"height":height},
            "coordinateSystem":"Work image pixels; origin at top-left"}


def reconstruct(cache,output,image,profile,source="refined",reference=None):
    """The new heatmap runs through the original typed graph and wall repair."""
    if reference is None:
        old={"wallLogits":output["wallLogits"],"junctionLogits":output["geometryJunctionLogits"]}
        reference=final_decode(apply_prediction(cache,old),image)
    prediction=graph_prediction(cache,output,profile,source)
    evidence=apply_prediction(cache,prediction)
    candidate=final_decode(evidence,image)
    rooms,guard=guarded_labels(reference["room_mask"],candidate["room_mask"],reference["icon_mask"],
                               output["wallLogits"],image,profile["guard"])
    graph=deepcopy(candidate["graph"])
    vectors=vector_graph(graph,rooms,reference["icon_mask"])
    graph.update(vectors)
    graph["wallVectors"]=[{"points":edge["points"],"widthWorkPixels":edge["widthWorkPixels"],"source":edge["source"]} for edge in vectors["edges"]]
    graph["integration"]={"profile":profile,"junctionSource":source,"typedOrientationPrior":"official13 channels; not newly trained types",
       "rawCandidateRoomPixelChanges":int(np.count_nonzero(candidate["room_mask"]!=reference["room_mask"])),
       "finalRoomPixelChanges":int(np.count_nonzero(rooms!=reference["room_mask"])),"guard":guard,
       "newHeatmapActuallyPassedToDecoder":True}
    return {"room_mask":rooms,"icon_mask":reference["icon_mask"].copy(),"graph":graph},prediction


def line_mask(graph):
    height,width=graph["workSize"]["height"],graph["workSize"]["width"]
    mask=np.zeros((height,width),np.uint8)
    for edge in graph["edges"]:
        first,last=np.rint(edge["points"]).astype(int)
        cv2.line(mask,tuple(first),tuple(last),1,1,lineType=cv2.LINE_8)
    return mask.astype(bool)


def geometry_set(graph):
    """Ignore scores so confidence-only changes cannot count as new geometry."""
    return {tuple(sorted(tuple(np.round(p,1)) for p in edge["points"])) for edge in graph["edges"]}
