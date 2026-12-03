"""2D ROI measurements with explicitly defined denominators."""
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


def measure(signal, inferred, boundary, valid, px, spur_um=20, boundary_length_mm=None,
            skeleton_settings=None):
    xx = np.arange(signal.shape[1])[None, :]
    cornea = (xx > boundary[:, None]) & valid
    signal = signal & cornea
    inferred = inferred & cornea
    final = signal | inferred
    from .skeleton import compute, resolve_settings
    skeleton_config = resolve_settings(skeleton_settings or {}, default_spur=spur_um)
    skeleton, graph, skeleton_stats = compute(final, px, skeleton_config, boundary=boundary)
    area = np.count_nonzero(cornea) * px**2 / 1e6
    if area <= 0:
        raise ValueError('No imaged corneal area inside boundary')
    supported_area = np.count_nonzero(signal) * px**2 / 1e6
    segmented_area = np.count_nonzero(final) * px**2 / 1e6
    length = skeleton_stats['skeleton_length_mm']
    if boundary_length_mm is None:
        boundary_length_mm = float(np.hypot(np.diff(boundary), 1).sum() * px / 1000)
    if not np.isfinite(boundary_length_mm) or boundary_length_mm <= 0:
        raise ValueError('Measured boundary length must be positive')
    reach = np.where(signal, np.maximum(xx - boundary[:, None], 0) * px, 0).max(axis=1)
    rows_valid = cornea.any(axis=1)
    distances = np.maximum(xx - boundary[:, None], 0) * px
    result = {
        'boundary_length_mm': boundary_length_mm,
        'vessel_area_per_boundary_mm2_per_mm': supported_area / boundary_length_mm,
        'skeleton_length_per_boundary_mm_per_mm': length / boundary_length_mm,
        'filled_vessel_area_per_boundary_mm2_per_mm': segmented_area / boundary_length_mm,
        'corneal_area_mm2': area, 'vessel_area_mm2': supported_area,
        'coverage_percent': 100 * supported_area / area,
        'filled_vessel_area_mm2': segmented_area,
        'filled_coverage_percent': 100 * segmented_area / area,
        'skeleton_length_mm': length, 'length_density_mm_per_mm2': length / area,
        'mean_inward_reach_um': float(reach[rows_valid].mean()),
        'max_inward_reach_um': float(reach.max()),
        'mean_vessel_distance_um': float(distances[signal].mean()) if signal.any() else 0.,
        'added_fill_area_mm2': float(np.count_nonzero(inferred & ~signal) * px**2 / 1e6),
        'touches_inward_roi_edge': bool(np.any(final[:, -1])),
    }
    result.update(skeleton_stats)
    return result, {'cornea': cornea, 'signal': signal, 'fill': inferred,
                    'vessels': final, 'skeleton': skeleton, 'boundary_x': boundary, **graph}

