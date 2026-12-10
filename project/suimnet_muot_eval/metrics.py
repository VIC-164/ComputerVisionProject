"""Segmentation metrics: IoU, Mean Absolute Error and the weighted F-measure.

Weighted F-measure follows Margolin, Zelnik-Manor & Tal, "How to Evaluate
Foreground Maps?" (CVPR 2014), a line-by-line port of their MATLAB WFb.m:

    F^w_beta = (1 + beta^2) * P^w * R^w / (beta^2 * P^w + R^w)

where P^w and R^w are precision and recall computed from errors that are
(a) spread to account for neighbouring-pixel dependency and (b) weighted by
distance to the foreground, so near misses cost less than far-away ones.
"""
import numpy as np
from scipy.ndimage import convolve, distance_transform_edt

EPS = np.finfo(np.float64).eps


def iou(pred_bin, gt):
    """Foreground IoU of two boolean masks."""
    inter = np.logical_and(pred_bin, gt).sum()
    union = np.logical_or(pred_bin, gt).sum()
    return float(inter / union) if union else 1.0


def mae(pred, gt):
    """Mean absolute error between a [0, 1] map and a binary mask."""
    return float(np.mean(np.abs(pred.astype(np.float64) - gt.astype(np.float64))))


def _gauss2d(shape=(7, 7), sigma=5.0):
    m, n = [(s - 1) / 2 for s in shape]
    y, x = np.ogrid[-m:m + 1, -n:n + 1]
    h = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0
    s = h.sum()
    return h / s if s else h


_K = _gauss2d()


def weighted_fmeasure(pred, gt, beta2=1.0):
    """Margolin et al. weighted F-measure.

    pred: float map in [0, 1]; gt: boolean mask (must contain foreground).
    beta2 is beta squared; 1.0 matches the original paper and code.
    Returns (F^w, P^w, R^w).
    """
    gt = gt.astype(bool)
    pred = pred.astype(np.float64)
    if not gt.any():
        raise ValueError("weighted F-measure is undefined for an empty ground truth")

    # distance from every background pixel to the nearest foreground pixel
    dst, idx = distance_transform_edt(~gt, return_indices=True)
    E = np.abs(pred - gt)
    Et = E.copy()
    bg = ~gt
    Et[bg] = Et[idx[0][bg], idx[1][bg]]          # pixel dependency
    EA = convolve(Et, _K, mode="constant", cval=0.0)
    min_E_EA = E.copy()
    sel = gt & (EA < E)
    min_E_EA[sel] = EA[sel]
    B = np.ones_like(E)                           # pixel importance
    B[bg] = 2.0 - np.exp(np.log(0.5) / 5.0 * dst[bg])
    Ew = min_E_EA * B

    TPw = gt.sum() - Ew[gt].sum()
    FPw = Ew[bg].sum()
    R = 1.0 - Ew[gt].mean()
    P = TPw / (TPw + FPw + EPS)
    F = (1.0 + beta2) * R * P / (R + beta2 * P + EPS)
    return float(F), float(P), float(R)


if __name__ == "__main__":
    # quick self-checks
    gt = np.zeros((60, 80), bool); gt[20:40, 30:50] = True
    assert abs(weighted_fmeasure(gt.astype(float), gt)[0] - 1) < 1e-6
    assert mae(gt.astype(float), gt) == 0 and iou(gt, gt) == 1
    shifted = np.roll(gt, 3, axis=1).astype(float)
    far = np.roll(gt, 10, axis=1).astype(float)
    f_near, f_far = weighted_fmeasure(shifted, gt)[0], weighted_fmeasure(far, gt)[0]
    assert 0 < f_far < f_near < 1, (f_near, f_far)
    assert weighted_fmeasure(np.zeros_like(gt, float), gt)[0] < 1e-6
    print(f"ok  Fw(perfect)=1  Fw(3px shift)={f_near:.3f}  Fw(10px shift)={f_far:.3f}")
