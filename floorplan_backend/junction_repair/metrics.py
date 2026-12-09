"""Point NMS happens on the native grid before coordinate conversion."""
import numpy as np
from scipy import ndimage
import torch
from ..structure_metrics import match_points
from ..single_model_ablation.metrics import heatmap_points


def native_points(logits,threshold=.5):
    probability=logits.detach().sigmoid().amax(1)[0].cpu().numpy()
    maxima=(probability>=threshold)&(probability==ndimage.maximum_filter(probability,3))
    labels,count=ndimage.label(maxima,np.ones((3,3)))
    centers=ndimage.center_of_mass(maxima,labels,range(1,count+1)) if count else []
    height,width=probability.shape
    return np.asarray([[x*128/width,y*128/height] for y,x in centers],dtype=float).reshape(-1,2)


def junctions(prediction,truth):
    actual=heatmap_points(truth["shapeJunction"])
    native=native_points(prediction["junctionLogits"])
    resized=heatmap_points(prediction["junctionLogits"].sigmoid())
    tolerance=np.hypot(128,128)*.01
    return {"native":match_points(native,actual,tolerance)[1],
            "resampled128":match_points(resized,actual,tolerance)[1],
            "predictedPoints":native.tolist(),"truthPoints":actual.tolist()}


def average(rows):
    keys=("centerline","junction","wallIoU","nativeJunctionF1","resampledJunctionF1")
    result={}
    for key in keys:
        values=[r[key] for r in rows if r.get(key) is not None]
        result[key]=float(np.mean(values)) if values else None
    return result


def selection_score(values,family,baseline_wall=None):
    point=values["nativeJunctionF1"] or 0.
    center=values["centerline"] or 0.
    junction=values["junction"] or 0.
    if family=="hawp":
        return .5*center+.25*junction+.25*point
    wall=values["wallIoU"] or 0.
    penalty=2*max(0,(baseline_wall or 0)-wall)
    return .4*wall+.25*center+.15*junction+.2*point-penalty
