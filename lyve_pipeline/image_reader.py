"""Read calibrated, single-channel pipeline TIFF inputs."""
import json
from pathlib import Path
import numpy as np
import tifffile


def read_image(path, stride=4, channel=None, role='lyve'):
    path = Path(path)
    if path.suffix.lower() not in {'.tif', '.tiff'}:
        raise ValueError(f'Unsupported image format: {path}')
    if not isinstance(stride, int) or isinstance(stride, bool) or stride < 1:
        raise ValueError('stride must be a positive integer')
    if channel not in (None, 0):
        raise ValueError('Pipeline TIFFs contain one channel; choose channel 0')
    with tifffile.TiffFile(path) as tif:
        try:
            info = json.loads(tif.pages[0].description)['lyve_pipeline']
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f'{path}: missing pipeline TIFF calibration; export from the original CZI') from exc
        if info.get('schema_version') != 1 or info.get('role') != role:
            raise ValueError(f'{path}: incompatible TIFF schema or channel role')
        meta = dict(info['source_metadata'])
        series = tif.series[0]
        if len(tif.series) != 1 or series.axes != 'YX' or list(series.shape) != meta['shape']:
            raise ValueError(f'{path}: TIFF must be one 2D plane with its recorded shape')
        if str(series.dtype) != meta['dtype'] or meta['stride'] != 1:
            raise ValueError(f'{path}: TIFF must preserve native dtype and full resolution')
        pixel = np.asarray(meta['pixel_um'])
        origin = np.asarray(meta['origin_um'])
        if pixel.shape != (2,) or not np.isfinite(pixel).all() or min(pixel) <= 0 or not np.isclose(*pixel, rtol=1e-5):
            raise ValueError(f'{path}: invalid pixel calibration')
        if origin.shape != (2,) or not np.isfinite(origin).all():
            raise ValueError(f'{path}: invalid stage origin')
        rectangles = np.asarray(meta['valid_rectangles_xywh'])
        if rectangles.ndim != 2 or rectangles.shape[1] != 4 or not len(rectangles) or not np.isfinite(rectangles).all() or np.any(rectangles[:, 2:] <= 0):
            raise ValueError(f'{path}: invalid tile coverage')
        data = series.asarray()[::stride, ::stride].copy()
    valid = np.zeros(data.shape, dtype=bool)
    for x, y, w, h in rectangles:
        valid[max(0, int(np.ceil(y / stride))):int(np.ceil((y+h) / stride)),
              max(0, int(np.ceil(x / stride))):int(np.ceil((x+w) / stride))] = True
    meta.update(source_czi=meta['file'], source_channel_index=meta['channel_index'],
                file=str(path.resolve()), channel_index=0, stride=stride,
                source_sha256=info['source_sha256'], input_format='calibrated_tiff',
                missing_fraction=float(1 - valid.mean()))
    return data, valid, meta
