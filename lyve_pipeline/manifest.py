from pathlib import Path
import hashlib
import json
import os
import tempfile
from .pairing import PairingError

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

def fingerprint_pairs(pairs):
    """Hash each input once, including shared brightfield images."""
    paths = {path for pair in pairs for path in (pair.brightfield, pair.lyve)}
    files = {path: fingerprint(path) for path in paths}
    return [dict(sample_id=p.sample_id, brightfield=files[p.brightfield], lyve=files[p.lyve])
            for p in pairs]


def atomic_json(path, data):
    """Replace a JSON document only after its complete contents reach disk."""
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
