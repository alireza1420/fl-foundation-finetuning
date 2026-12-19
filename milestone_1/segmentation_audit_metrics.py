"""Original-pixel binary segmentation metrics, shared by both validation tracks."""
from collections import Counter, defaultdict
from statistics import mean

import numpy as np


METRICS=('pixel_accuracy','dice','iou','fnr','fpr','recall','specificity',
         'precision','youden_j','hd95_px')


def _ratio(num, den):
    return num/den if den else None


def _edge(mask):
    p=np.pad(mask,1)
    return mask & ~(p[:-2,1:-1] & p[2:,1:-1] & p[1:-1,:-2] & p[1:-1,2:])


def measure(pred, target, *, hd95=True):
    """Binary arrays HxW; HD95 = max of two directed P95s; undefined if either contour empty."""
    pred=np.asarray(pred); target=np.asarray(target)
    if pred.ndim!=2 or pred.shape!=target.shape or not pred.size:
        raise ValueError('Expected aligned nonempty HxW arrays.')
    for a in (pred,target):
        if a.dtype!=np.bool_ and not np.all((a==0)|(a==1)):
            raise ValueError('Expected booleans or 0/1 masks.')
    pred=pred.astype(bool,copy=False); target=target.astype(bool,copy=False)
    tp=int(np.count_nonzero(pred & target))
    fg_pred=int(np.count_nonzero(pred))
    fg_true=int(np.count_nonzero(target))
    fp,fn=fg_pred-tp,fg_true-tp
    tn=pred.size-tp-fp-fn
    recall=_ratio(tp,tp+fn); specificity=_ratio(tn,tn+fp)
    dist=None
    if not hd95:
        status='not_requested'
    elif fg_pred==fg_true==0:
        status='both_empty'
    elif not fg_pred:
        status='empty_prediction'
    elif not fg_true:
        status='empty_target'
    else:
        from scipy.ndimage import distance_transform_edt
        a,b=_edge(pred),_edge(target)
        dist=float(max(np.percentile(distance_transform_edt(~b)[a],95),
                       np.percentile(distance_transform_edt(~a)[b],95)))
        status='defined'
    return dict(tp=tp,tn=tn,fp=fp,fn=fn,pixel_accuracy=(tp+tn)/pred.size,
                dice=_ratio(2*tp,2*tp+fp+fn),iou=_ratio(tp,tp+fp+fn),
                fnr=_ratio(fn,tp+fn),fpr=_ratio(fp,tn+fp),recall=recall,
                specificity=specificity,precision=_ratio(tp,tp+fp),
                youden_j=recall+specificity-1 if recall is not None and specificity is not None else None,
                hd95_px=dist,hd95_status=status)


def patient_macro(rows):
    """Group one model/condition at a time; per patient frame means, then equally weighted patient means."""
    groups=defaultdict(list)
    for row in rows:
        groups[str(row['pid'])].append(row)
    if not groups:
        raise ValueError('No rows.')
    def agg(rr):
        valid={m:[r[m] for r in rr if r[m] is not None] for m in METRICS}
        return {m:mean(v) if v else None for m,v in valid.items()}, {m:len(v) for m,v in valid.items()}
    patients=[]
    statuses=Counter()
    for pid,rr in sorted(groups.items()):
        stats,counts=agg(rr)
        status=Counter(r['hd95_status'] for r in rr)
        statuses.update(status)
        patients.append(dict(pid=pid,n_frames=len(rr),**stats,valid_frame_counts=counts,
                             hd95_status_counts=dict(sorted(status.items()))))
    stats,counts=agg(patients)
    return patients,dict(**stats,n_frames=sum(len(r) for r in groups.values()),n_patients=len(groups),
                         valid_patient_counts=counts,hd95_status_counts=dict(sorted(statuses.items())))