from dataclasses import dataclass
from pathlib import Path
import json
import re

IMAGE_EXTENSIONS = ('.ome.tiff', '.ome.tif', '.tiff', '.tif')
SUFFIXES = {'brightfield': '_brightfield', 'lyve': '_lyve'}

class PairingError(ValueError):
    pass

@dataclass(frozen=True)
class ImagePair:
    sample_id: str
    brightfield: Path
    lyve: Path

    def as_dict(self):
        return {'sample_id': self.sample_id, 'brightfield': str(self.brightfield),
                'lyve': str(self.lyve)}

def image_stem(path):
    """Remove a supported image extension, case-insensitively."""
    for ext in IMAGE_EXTENSIONS:
        if path.name.casefold().endswith(ext):
            return path.name[:-len(ext)]
    return None

def validate_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value):
        raise PairingError(f'Invalid sample ID {value!r}; use letters, numbers, _, - or .')
    return value

def _validate_file(path):
    if image_stem(path) is None:
        raise PairingError(f'Unsupported image type: {path.name}. Use calibrated TIFF files.')
    if not path.is_file():
        raise PairingError(f'Image is missing: {path}')
    if path.stat().st_size == 0:
        raise PairingError(f'Image is empty: {path}')

def discover_pairs(input_dir, recursive=False):
    """Match a shared sample prefix. Never pair by directory order or similarity."""
    input_dir = Path(input_dir).resolve()
    if not input_dir.is_dir():
        raise PairingError(f'Input folder does not exist: {input_dir}')
    groups, errors = {}, []
    paths = input_dir.rglob('*') if recursive else input_dir.iterdir()
    for path in sorted(paths):
        if not path.is_file() or any(p.startswith('.') for p in path.relative_to(input_dir).parts):
            continue
        stem = image_stem(path)
        if stem is None:
            if path.suffix.casefold() in {'.png', '.jpg', '.jpeg'}:
                errors.append(f'{path.name}: use calibrated TIFF files for this pipeline')
            continue
        role = next((k for k, suffix in SUFFIXES.items() if stem.casefold().endswith(suffix)), None)
        if role is None:
            errors.append(f'{path.name}: filename must end with _brightfield or _LYVE before the extension')
            continue
        sample = stem[:-len(SUFFIXES[role])]
        try:
            validate_id(sample)
            _validate_file(path)
        except PairingError as exc:
            errors.append(str(exc))
            continue
        group = groups.setdefault(sample.casefold(), {'id': sample})
        if role in group:
            errors.append(f'{sample}: duplicate {role} inputs: {group[role].name}, {path.name}')
        else:
            group[role] = path.resolve()
            if role == 'brightfield':
                group['id'] = sample
    pairs = []
    for _, group in sorted(groups.items()):
        missing = [role for role in SUFFIXES if role not in group]
        if missing:
            errors.append(f'{group["id"]}: missing {", ".join(missing)} input')
        else:
            pairs.append(ImagePair(group['id'], group['brightfield'], group['lyve']))
    if errors:
        raise PairingError('\n'.join(errors))
    if not pairs:
        raise PairingError('No image pairs found. Add sample1_brightfield.tiff and sample1_LYVE.tiff to input_data.')
    return pairs

def explicit_pairs(input_dir, pairs_file):
    """Explicit mapping supports differently named files or a shared brightfield."""
    input_dir = Path(input_dir).resolve()
    try:
        entries = json.loads(Path(pairs_file).read_text())
    except (OSError, ValueError) as exc:
        raise PairingError(f'Cannot read pair list: {exc}') from exc
    if not isinstance(entries, list) or not entries:
        raise PairingError('The pair list must be a nonempty JSON list.')
    pairs, ids, lyve_files = [], set(), set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {'sample_id', 'brightfield', 'lyve'}:
            raise PairingError('Each pair needs exactly sample_id, brightfield, and lyve.')
        sample = validate_id(entry['sample_id'])
        if sample.casefold() in ids:
            raise PairingError(f'Duplicate sample ID: {sample}')
        ids.add(sample.casefold())
        paths = {}
        for role in SUFFIXES:
            value = entry[role]
            if not isinstance(value, str) or not value:
                raise PairingError(f'{sample}: {role} must be a relative filename.')
            rel = Path(value)
            if rel.is_absolute() or '..' in rel.parts:
                raise PairingError(f'{sample}: {role} path must be inside input_data.')
            path = input_dir / rel
            _validate_file(path)
            paths[role] = path.resolve()
        if paths['brightfield'] == paths['lyve']:
            raise PairingError(f'{sample}: brightfield and LYVE cannot be the same file.')
        if paths['lyve'] in lyve_files:
            raise PairingError(f'{sample}: LYVE file is assigned more than once.')
        lyve_files.add(paths['lyve'])
        pairs.append(ImagePair(sample, paths['brightfield'], paths['lyve']))
    return pairs
