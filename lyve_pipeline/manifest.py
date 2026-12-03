from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import shutil
import tempfile
from . import __version__
from .pairing import PairingError, validate_id

def fingerprint(path):
    before = path.stat()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise PairingError(f'Input changed while being read: {path}')
    return {'path': str(path), 'bytes': after.st_size, 'sha256': digest.hexdigest()}

def prepare_run(pairs, config, run_name=None):
    """Prepare an auditable input manifest. This does not process image pixels."""
    run_name = run_name or datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%S_%fZ')
    validate_id(run_name)
    output_dir = config['output_dir']
    destination = output_dir / run_name
    if destination.exists():
        raise PairingError(f'Run already exists; use a new run name: {destination}')
    cache, rows = {}, []
    for pair in pairs:
        row = {'sample_id': pair.sample_id}
        for role in ['brightfield', 'lyve']:
            path = getattr(pair, role)
            if path not in cache:
                cache[path] = fingerprint(path)
            row[role] = cache[path]
        rows.append(row)
    document = {'pipeline_version': __version__,
                'created_utc': datetime.now(timezone.utc).isoformat(),
                'status': 'inputs_paired',
                'validation_scope': 'Filenames, pair completeness, file existence, sizes, and checksums; image metadata and pixel content not yet validated.',
                'analysis_run': False,
                'planned_analysis_mode': config['analysis_mode'],
                'input_dir': str(config['input_dir']),
                'pairs': rows,
                'next_stages': ['read_image_metadata', 'maximum_intensity_projection_lyve_z',
                                'register_brightfield_to_roi', 'review_limbus_boundary',
                                'segment_lyve_2d', 'skeletonize_2d', 'quantify_2d', 'export']}
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='preparing_', dir=output_dir))
    try:
        (temporary / 'input_manifest.json').write_text(json.dumps(document, indent=2) + '\n')
        # Reserve a new directory atomically so an existing run is never replaced.
        destination.mkdir()
        try:
            (temporary / 'input_manifest.json').rename(destination / 'input_manifest.json')
        except BaseException:
            destination.rmdir()
            raise
    finally:
        shutil.rmtree(temporary)
    return destination / 'input_manifest.json'
