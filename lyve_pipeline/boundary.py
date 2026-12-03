"""Saved PCHIP boundaries with explicitly bounded tangent extensions at ROI edges."""
import numpy as np
from scipy.interpolate import PchipInterpolator


def boundary_geometry(points, roi_height_um, max_extension_um=0):
    p = np.asarray(points, dtype=float)
    if (p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all()
            or np.any(np.diff(p[:, 0]) <= 0) or not np.isfinite(roi_height_um)
            or roi_height_um <= 0 or not np.isfinite(max_extension_um) or max_extension_um < 0):
        raise ValueError('Boundary points and extension limit must be finite and valid')
    gaps = [max(0., p[0, 0]), max(0., roi_height_um-p[-1, 0])]
    if max(gaps) > max_extension_um + 1e-9:
        raise ValueError('Boundary points must span the measured ROI; requested edge extension exceeds its limit')
    if p[0, 0] >= roi_height_um or p[-1, 0] <= 0:
        raise ValueError('Boundary does not overlap the ROI')
    spline = PchipInterpolator(p[:, 0], p[:, 1], extrapolate=False)
    derivative = spline.derivative()
    slopes = [float(derivative(p[0, 0])), float(derivative(p[-1, 0]))]

    def evaluate(v):
        v = np.asarray(v, dtype=float)
        result = spline(np.clip(v, p[0, 0], p[-1, 0]))
        result = np.where(v < p[0, 0], p[0, 1]+slopes[0]*(v-p[0, 0]), result)
        result = np.where(v > p[-1, 0], p[-1, 1]+slopes[1]*(v-p[-1, 0]), result)
        return np.where((v >= min(0., p[0, 0])) & (v <= max(roi_height_um, p[-1, 0])), result, np.nan)

    def slope(v):
        return derivative(np.clip(v, p[0, 0], p[-1, 0]))

    return evaluate, slope, dict(method='endpoint_tangent', start_extension_um=gaps[0],
        end_extension_um=gaps[1], max_extension_um=max_extension_um, endpoint_slopes=slopes,
        original_curve_preserved=True)
