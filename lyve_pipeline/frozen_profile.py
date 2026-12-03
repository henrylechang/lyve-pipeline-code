"""Resolve a versioned segmentation snapshot; skeleton settings stay independent."""
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f'Frozen segmentation checksum mismatch: {path}')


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



if __name__ == '__main__':
    config = json.loads((ROOT/'config.json').read_text())
    expand_profile(json.loads((ROOT/config['analysis_file']).read_text()))
    print('Model, frozen mask code and analysis profile checksums verified.')
