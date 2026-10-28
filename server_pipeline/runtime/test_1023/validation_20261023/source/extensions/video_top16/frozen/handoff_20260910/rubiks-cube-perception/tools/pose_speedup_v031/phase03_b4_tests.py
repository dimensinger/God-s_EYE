"""Constructed point-set perturbations for the B4 representation risk."""
import json
import numpy as np
from tools.pose_speedup_v03.l0_retrieval import feature
from .b4_retrieval import assignment_cost,decode
from .phase00 import RUN
from .phase01 import write

OUT=RUN/"phase03/B4"

def record(vertices,centers,roi=(0.,0.,100.,100.)):
    return dict(observed_rois=[dict(roi=list(roi),points={
        "vertex":[dict(xy_roi_norm=list(x)) for x in vertices],
        "center":[dict(xy_roi_norm=list(x)) for x in centers]})])

def compare(a,b,penalty):
    fa=feature(a);fb=feature(b);pa=decode(fa);pb=decode(fb)
    return dict(sorted_feature_l2_distance=float(np.linalg.norm(fa-fb)),
                set_assignment_distance=float(sum(assignment_cost(pa[k],pb[k],penalty)
                                                  for k in ("vertex","center"))))

def same_pixels_new_roi(points,roi):
    """Keep points in their original image pixels while changing the crop."""
    left,top,right,bottom=roi
    return [((100.*x-left)/(right-left),(100.*y-top)/(bottom-top)) for x,y in points]

def main():
    penalty=json.loads((OUT/"unmatched_penalty.json").read_text())["value"]
    v=[(.49,.20),(.51,.80),(.2,.5),(.8,.5)]
    c=[(.5,.2),(.5,.8)]
    base=record(v,c)
    changed_roi=(5.,-3.,112.,103.)
    cases={
        "list_reorder":record(list(reversed(v)),list(reversed(c))),
        "one_missing_vertex":record(v[1:],c),
        "one_extra_vertex":record(v+[(.93,.91)],c),
        "close_x_order_crossing":record([(.52,.2),(.48,.8),(.2,.5),(.8,.5)],c),
        "coherent_roi_resize":record(v,c,roi=(10.,15.,210.,215.)),
        "same_pixels_shifted_resized_roi":record(
            same_pixels_new_roi(v,changed_roi),
            same_pixels_new_roi(c,changed_roi),roi=changed_roi)}
    results={name:compare(base,item,penalty) for name,item in cases.items()}
    if any(results[name]["set_assignment_distance"]>1e-10 for name in ("list_reorder","coherent_roi_resize")):
        raise RuntimeError("Point-set distance lost permutation or ROI-normalization invariance")
    if results["close_x_order_crossing"]["sorted_feature_l2_distance"] < 10*results["close_x_order_crossing"]["set_assignment_distance"]:
        raise RuntimeError("Constructed coordinate crossing did not show the expected slot sensitivity")
    if any(results["same_pixels_shifted_resized_roi"][k] <= 0. for k in ("sorted_feature_l2_distance","set_assignment_distance")):
        raise RuntimeError("Shifted/resized ROI failed to perturb normalized point coordinates")
    write(OUT/"representation_perturbations.json",dict(unmatched_penalty=penalty,cases=results,
          constructed_inputs=dict(base=base,perturbations=cases),
          interpretation="The coherent resize holds normalized positions fixed and tests invariance only. The shifted/resized ROI holds image pixels fixed and changes normalized positions. These constructed cases expose representation behavior, not expected accuracy."))

if __name__=="__main__":main()
