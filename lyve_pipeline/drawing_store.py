"""Durable, restartable boundary drafts, kept separate from analysis validation."""
from datetime import datetime, timezone
import hashlib
import json
import numpy as np
from .manifest import atomic_json, fingerprint_pairs


def dataset_key(pairs, settings):
    inputs = [dict(sample_id=r['sample_id'], limbus_side=settings['samples'][r['sample_id']]['limbus_side'],
                   brightfield=r['brightfield']['sha256'], lyve=r['lyve']['sha256'])
              for r in fingerprint_pairs(pairs)]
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
