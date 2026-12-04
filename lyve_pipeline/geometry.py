"""Coordinate registration and contextual limbus estimation (micrometres)."""
import numpy as np
from scipy import ndimage as ndi


def orient(image, side):
    if side == 'top':
        return image.T
    if side == 'bottom':
        return image.T[:, ::-1]
    if side == 'right':
        return image[:, ::-1]
    if side == 'left':
        return image
    raise ValueError('limbus_side must be top, bottom, left, or right')


def original_xy(u, v, side, shape, pixel_um):
    """u: inward axis, v: tangential axis. Return original-grid x,y in um."""
    h, w = shape
    if side == 'top':
        return v, u
    if side == 'bottom':
        return v, (h - 1) * pixel_um - u
    if side == 'right':
        return (w - 1) * pixel_um - u, v
    if side == 'left':
        return u, v
    raise ValueError(side)


def sample_brightfield(bf, bf_meta, lyve_meta, side, shape, pixel_um, u, v, stride):
    x, y = original_xy(u, v, side, shape, pixel_um)
    x = (x + lyve_meta['origin_um'][0] - bf_meta['origin_um'][0]) / (bf_meta['pixel_um'][0] * stride)
    y = (y + lyve_meta['origin_um'][1] - bf_meta['origin_um'][1]) / (bf_meta['pixel_um'][1] * stride)
    return ndi.map_coordinates(bf.astype(np.float32), [y, x], order=1, mode='constant', cval=0)


def register_pair(bf, bm, lv, lm, side, px, stride):
    """Use the same orientation and brightfield sampling for drawing and analysis."""
    if side == 'auto':
        side = infer_side(bf, bm, lm, lv.shape, px, stride)
    lyve = orient(lv, side)
    yy, xx = np.indices(lyve.shape)
    aligned = sample_brightfield(bf, bm, lm, side, lv.shape, px, xx * px, yy * px, stride)
    return aligned, lyve, side


def whole_brightfield_view(bf, bm, lm, side, roi_shape, roi_pixel_um, stride, preview_stride=4):
    """Whole stitched brightfield in the same physical (u,v) frame as the ROI."""
    step = bm['pixel_um'][0] * stride
    dx, dy = np.asarray(bm['origin_um']) - lm['origin_um']
    if side == 'left':
        u0, v0 = dx, dy
    elif side == 'top':
        u0, v0 = dy, dx
    elif side == 'right':
        u0 = (roi_shape[1] - 1) * roi_pixel_um - dx - (bf.shape[1] - 1) * step
        v0 = dy
    elif side == 'bottom':
        u0 = (roi_shape[0] - 1) * roi_pixel_um - dy - (bf.shape[0] - 1) * step
        v0 = dx
    else:
        raise ValueError(side)
    return orient(bf, side)[::preview_stride, ::preview_stride], {
        'u0': float(u0), 'v0': float(v0), 'step': float(step * preview_stride)}


def infer_side(bf, bm, lm, shape, px, stride):
    """Pick the peripheral end from brightfield pigment, without fitting a boundary."""
    y, x = np.meshgrid(np.arange(0, shape[0], 8), np.arange(0, shape[1], 8), indexing='ij')
    patch = sample_brightfield(bf, bm, lm, 'left', shape, px, x * px, y * px, stride)
    h, w = patch.shape
    bands = {'top': patch[:max(1, h//4)], 'bottom': patch[-max(1, h//4):],
             'left': patch[:, :max(1, w//4)], 'right': patch[:, -max(1, w//4):]}
    candidates = ['top', 'bottom'] if h > 1.5*w else ['left', 'right'] if w > 1.5*h else list(bands)
    def score(side):
        band = bands[side]
        valid = band > 10
        return float(((band < 210) & valid).sum() / max(1, valid.sum()))
    return max(candidates, key=score)


def boundary_context(bf, bm, lm, side, shape, px, stride, settings):
    h, w = orient(np.empty(shape, dtype=np.uint8), side).shape
    step = settings['context_step_um']
    margin = settings['context_margin_um']
    u = np.arange(-650, (w - 1) * px + 650, step)
    v = np.arange(-margin, (h - 1) * px + margin, step)
    uu, vv = np.meshgrid(u, v)
    ctx = sample_brightfield(bf, bm, lm, side, shape, px, uu, vv, stride)
    return ctx, u, v
