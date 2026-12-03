"""Durable, restartable boundary drafts, kept separate from analysis validation."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from .manifest import fingerprint


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def dataset_key(pairs, settings):
    files = {}
    inputs = []
    for pair in pairs:
        record = {'sample_id': pair.sample_id,
                  'limbus_side': settings['samples'][pair.sample_id]['limbus_side']}
        for role in ['brightfield', 'lyve']:
            path = getattr(pair, role)
            if path not in files:
                files[path] = fingerprint(path)['sha256']
            record[role] = files[path]
        inputs.append(record)
    geometry = {k: settings[k] for k in ['analysis_stride', 'brightfield_stride', 'lyve_channel']}
    return hashlib.sha256(json.dumps({'inputs': inputs, 'geometry': geometry}, sort_keys=True).encode()).hexdigest()


def validate_draft(curves, sample_ids):
    """Accept incomplete drawings, but never corrupt or non-finite coordinates."""
    if not isinstance(curves, dict) or set(curves) != set(sample_ids):
        raise ValueError('Draft sample names do not match this dataset')
    result = {}
    for key, values in curves.items():
        if not isinstance(values, list) or len(values) > 20000:
            raise ValueError(f'{key}: invalid point list')
        if not values:
            result[key] = []
            continue
        points = np.asarray(values, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError(f'{key}: boundary coordinates must be finite [v, u] pairs')
        result[key] = points.tolist()
    return result


def save_draft(state, folder, curves):
    clean = validate_draft(curves, [f['sample_id'] for f in state['frames']])
    document = {'schema_version': 1, 'dataset_key': state.get('dataset_key'),
                'updated_utc': datetime.now(timezone.utc).isoformat(), 'curves': clean}
    # A run-local copy remains available even if the shared restart store fails.
    atomic_json(folder / 'draft_boundaries.json', document)
    if state.get('draft_path'):
        atomic_json(state['draft_path'], document)
    state['curves'] = clean
    for frame in state['frames']:
        frame['points'] = clean[frame['sample_id']]
    return document


def restore_draft(path, key, sample_ids):
    if not path.exists():
        return None
    document = json.loads(path.read_text())
    if document.get('dataset_key') != key:
        raise ValueError('Saved drawings belong to a different dataset')
    return validate_draft(document['curves'], sample_ids)
