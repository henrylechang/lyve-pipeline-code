"""Boundary length and final vessel measurements in calibrated physical units."""
import numpy as np
from scipy.integrate import quad
from .boundary import boundary_geometry


def boundary_arc_length_mm(points_um, roi_height_um, max_extension_um=0):
    """Physical arc length of the drawn PCHIP curve within the measured ROI.

    Points are [v, u] in um. Drawing beyond the ROI is context only and does
    not enlarge the denominator. Integrate each polynomial span separately.
    """
    p = np.asarray(points_um, dtype=float)
    _, derivative, _ = boundary_geometry(p, roi_height_um, max_extension_um)
    breaks = np.r_[0., p[(p[:, 0] > 0) & (p[:, 0] < roi_height_um), 0], roi_height_um]
    length = sum(quad(lambda v: np.hypot(1., float(derivative(v))), a, b,
                      epsabs=1e-7, epsrel=1e-10)[0] for a, b in zip(breaks[:-1], breaks[1:]))
    return float(length / 1000)


def measure(mask, boundary, valid, px, boundary_length_mm, skeleton_settings):
    cornea = (np.arange(mask.shape[1])[None, :] > boundary[:, None]) & valid
    vessels = mask & cornea
    if not cornea.any():
        raise ValueError('No imaged corneal area inside boundary')
    if not np.isfinite(boundary_length_mm) or boundary_length_mm <= 0:
        raise ValueError('Measured boundary length must be positive')
    from .skeleton import compute, resolve_settings
    skeleton, graph, stats = compute(vessels, px, resolve_settings(skeleton_settings), boundary=boundary)
    stats.update(boundary_length_mm=boundary_length_mm,
                 vessel_area_mm2=np.count_nonzero(vessels) * px**2 / 1e6)
    return stats, {'vessels': vessels, 'skeleton': skeleton, 'boundary_x': boundary, **graph}
