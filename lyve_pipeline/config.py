"""Pipeline settings and verification of the frozen segmentation profile."""
from pathlib import Path
import copy
import hashlib
import json
import numpy as np
from .pairing import PairingError

ROOT = Path(__file__).resolve().parents[1]
BOUNDARY_DEFAULTS = dict(context_step_um=5, context_margin_um=1800,
                         pigment_intensity_max=210, search_inward_um=800)


def load_config(path):
    path = Path(path).resolve()
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise PairingError(f'Cannot read configuration: {exc}') from exc
    allowed = {'input_dir', 'output_dir', 'recursive', 'pairs_file', 'analysis_mode', 'analysis_file'}
    if not isinstance(data, dict) or set(data) - allowed:
        raise PairingError('Unknown configuration field. Use input_dir, output_dir, recursive, pairs_file, analysis_mode, analysis_file.')
    paths = {}
    for key in ('input_dir', 'output_dir', 'pairs_file', 'analysis_file'):
        value = data.get(key)
        required = key in ('input_dir', 'output_dir')
        if (required or value is not None) and (not isinstance(value, str) or not value):
            raise PairingError(f'{key} must be ' + ('a folder path.' if required else 'a path or null.'))
        paths[key] = (path.parent / value).resolve() if value is not None else None
    inputs, outputs = paths['input_dir'], paths['output_dir']
    if inputs == outputs or inputs in outputs.parents or outputs in inputs.parents:
        raise PairingError('Input and output folders must be separate, not nested.')
    recursive = data.get('recursive', False)
    if not isinstance(recursive, bool):
        raise PairingError('recursive must be true or false.')
    analysis_mode = data.get('analysis_mode', 'maximum_projection_2d')
    if analysis_mode != 'maximum_projection_2d':
        raise PairingError('analysis_mode must be maximum_projection_2d.')
    return paths | {'recursive': recursive, 'analysis_mode': analysis_mode}


def load_analysis(path, sample_ids):
    settings = json.loads(Path(path).read_text())
    if not isinstance(settings, dict):
        raise ValueError('Analysis settings must be an object')
    settings = expand_profile(settings)
    allowed = {'analysis_stride', 'brightfield_stride', 'lyve_channel',
               'boundary', 'display', 'samples', 'expected_lyve_dtype',
               'segmentation_backend', 'ilastik', 'skeleton', 'cleanup', 'segmentation_profile'}
    if not isinstance(settings, dict) or set(settings) - allowed:
        raise ValueError('Unknown analysis setting')
    if set(settings.get('samples', {})) != set(sample_ids):
        raise ValueError('Analysis samples must match input sample IDs exactly')
    for sample, record in settings['samples'].items():
        record.setdefault('limbus_side', 'auto')
        if set(record) - {'mouse', 'eye', 'condition', 'limbus_side', 'boundary_points_um', 'boundary_origin', 'boundary_extension_max_um'}:
            raise ValueError(f'{sample}: unknown sample metadata field')
        if not all(record.get(k) for k in ('mouse', 'eye', 'condition', 'limbus_side')):
            raise ValueError(f'{sample}: supply mouse, eye, condition, limbus_side')
        if record['condition'] not in ['Control', 'Treated'] or record['eye'] not in ['L', 'R']:
            raise ValueError(f'{sample}: eye must be L/R and condition Control/Treated')
        if record['limbus_side'] not in ['auto', 'top', 'bottom', 'left', 'right']:
            raise ValueError(f'{sample}: invalid limbus_side')
        extension = record.get('boundary_extension_max_um', 0)
        if isinstance(extension, bool) or not isinstance(extension, (int,float)) or not np.isfinite(extension) or extension < 0:
            raise ValueError('boundary_extension_max_um must be nonnegative')
    for key in ('analysis_stride', 'brightfield_stride'):
        settings.setdefault(key, 4)
        if not isinstance(settings[key], int) or isinstance(settings[key], bool) or settings[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    given = settings.get('boundary', {})
    if set(given) - set(BOUNDARY_DEFAULTS):
        raise ValueError('Unknown boundary parameter')
    settings['boundary'] = BOUNDARY_DEFAULTS | given
    for key, value in settings['boundary'].items():
        values = value if isinstance(value, list) else [value]
        if not values or not all(isinstance(x, (int, float)) and np.isfinite(x) and x >= 0 for x in values):
            raise ValueError(f'Invalid boundary.{key}')
    settings.setdefault('display', {'brightfield': [30, 1030], 'lyve': [0, 128]})
    if set(settings['display']) != {'brightfield', 'lyve'}:
        raise ValueError('Display needs brightfield and lyve ranges')
    for limits in settings['display'].values():
        if len(limits) != 2 or not np.isfinite(limits).all() or limits[0] >= limits[1]:
            raise ValueError('Display range must be finite and increasing')
    settings.setdefault('expected_lyve_dtype', 'uint8')
    settings.setdefault('lyve_channel', None)
    settings.setdefault('segmentation_backend', 'ilastik')
    if settings['segmentation_backend'] != 'ilastik':
        raise ValueError('This release uses the approved ilastik model')
    from . import ilastik_backend, skeleton, mask_cleanup
    settings['ilastik'] = ilastik_backend.resolve_settings(settings.get('ilastik', {}))
    if settings['analysis_stride'] != 1:
        raise ValueError('ilastik requires analysis_stride=1 to preserve the model training resolution')
    settings['skeleton'] = skeleton.resolve_settings(settings.get('skeleton', {}))
    settings['cleanup'] = mask_cleanup.validate_settings(settings.get('cleanup', {}))
    return settings


def expand_profile(settings):
    """Also accept identical expanded settings saved by the boundary editor."""
    settings = copy.deepcopy(settings)
    ref = settings.get('segmentation_profile')
    if ref is None:
        return settings  # Historical runs and explicit experimental configs.
    if not isinstance(ref, dict) or set(ref) != {'path', 'sha256'}:
        raise ValueError('segmentation_profile requires path and sha256')
    path = ROOT / ref['path']
    verify(path, ref['sha256'])
    profile = json.loads(path.read_text())
    if profile['version'] != 1:
        raise ValueError('Unsupported frozen segmentation profile version')
    fixed = profile['settings']
    verify(ROOT / fixed['ilastik']['project'], profile['model_sha256'])
    for name, digest in profile['source_sha256'].items():
        verify(ROOT / name, digest)
    for key, value in fixed.items():
        if key in settings:
            supplied = copy.deepcopy(settings[key])
            expected = copy.deepcopy(value)
            if key == 'ilastik':
                for item in (supplied, expected):
                    item['project'] = str((ROOT / item['project']).resolve())
            if supplied != expected:
                raise ValueError(f'{key} conflicts with frozen segmentation profile')
        settings[key] = copy.deepcopy(value)
    return settings


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f'Frozen segmentation checksum mismatch: {path}')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == '__main__':
    config = json.loads((ROOT/'config.json').read_text())
    expand_profile(json.loads((ROOT/config['analysis_file']).read_text()))
    print('Model, frozen mask code and analysis profile checksums verified.')
