"""Fixed 256-grid per-case metrics; HD95 and ASD in pixels, not millimetres."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.spatial import cKDTree


def evaluate_mask(pred, true, tolerance=2):
    pred=np.asarray(pred).astype(bool); true=np.asarray(true).astype(bool)
    intersection=np.logical_and(pred,true).sum()
    n1,n2=pred.sum(),true.sum()
    dice=float((2*intersection+1e-7)/(n1+n2+1e-7))
    iou=float((intersection+1e-7)/(np.logical_or(pred,true).sum()+1e-7))
    acc=float((pred==true).mean())
    sens=float(intersection/n2) if n2 else (1. if not n1 else 0.)
    neg=(~true).sum();spec=float(((~pred)&(~true)).sum()/neg) if neg else 1.
    tiou=iou if iou>=0.65 else 0.
    if not n1 and not n2:
        return dict(dice=1.,iou=1.,hd95=0.,asd=0.,boundary_f1=1.,sensitivity=1.,specificity=1.,accuracy=1.,threshold_iou=1.)
    if not n1 or not n2:
        penalty=float(np.hypot(*true.shape))
        return dict(dice=dice,iou=iou,hd95=penalty,asd=penalty,boundary_f1=0.,sensitivity=sens,specificity=spec,accuracy=acc,threshold_iou=tiou)
    pb=pred ^ binary_erosion(pred)
    tb=true ^ binary_erosion(true)
    dt_t=distance_transform_edt(~tb)
    dt_p=distance_transform_edt(~pb)
    ds1=dt_t[pb];ds2=dt_p[tb]
    hd95=float(max(np.percentile(ds1,95),np.percentile(ds2,95)))
    asd=float((ds1.sum()+ds2.sum())/(len(ds1)+len(ds2)))
    # One-to-one boundary matching within tolerance; greedy nearest-distance matching.
    xy1=np.argwhere(pb);xy2=np.argwhere(tb)
    tree=cKDTree(xy2)
    matched1=set();matched2=set();candidates=[]
    for i,pt in enumerate(xy1):
        for j in tree.query_ball_point(pt,tolerance):
            candidates.append((float(np.sum((pt-xy2[j])**2)),i,j))
    for d,i,j in sorted(candidates):
        if i not in matched1 and j not in matched2:matched1.add(i);matched2.add(j)
    hits=len(matched1)
    prec=hits/len(xy1);rec=hits/len(xy2)
    bf=2*prec*rec/(prec+rec+1e-8)
    return dict(dice=dice,iou=iou,hd95=hd95,asd=asd,boundary_f1=float(bf),
                sensitivity=sens,specificity=spec,accuracy=acc,threshold_iou=tiou)
