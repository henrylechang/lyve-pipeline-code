"""Read-only ilastik pixel classification of boundary-masked LYVE images."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import numpy as np
import h5py
import tifffile
from .manifest import fingerprint
from .geometry import orient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = dict(project='Ilastik/LYVE SEGMENTATION.ilp', executable=None,
                foreground_label=1, foreground_name='LYVE',
                expected_pixel_um=0.311962890625, num_threads=2,
                memory_mb=2048, timeout_seconds=3600)


def resolve_settings(given):
    if not isinstance(given, dict) or set(given) - set(DEFAULTS):
        raise ValueError('Unknown ilastik setting')
    config = DEFAULTS | given
    for key in ['foreground_label', 'num_threads', 'memory_mb', 'timeout_seconds']:
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f'ilastik.{key} must be a positive integer')
    if not isinstance(config['foreground_name'], str) or not config['foreground_name']:
        raise ValueError('ilastik.foreground_name is required')
    if not isinstance(config['expected_pixel_um'], (int, float)) or not np.isfinite(config['expected_pixel_um']) or config['expected_pixel_um'] <= 0:
        raise ValueError('ilastik.expected_pixel_um must be positive')
    if not isinstance(config['project'], str) or not config['project']:
        raise ValueError('ilastik.project is required')
    project = Path(config['project']).expanduser()
    config['project'] = str((PROJECT_ROOT / project).resolve())
    return config


def find_launcher(configured=None):
    def normalize(path):
        p = Path(path).expanduser()
        if p.suffix.lower() == '.app':
            p = p / 'Contents/ilastik-release/run_ilastik.sh'
        return p.resolve() if p.is_file() and os.access(p, os.X_OK) else None
    requested = configured or os.environ.get('ILASTIK_EXE')
    if requested:
        found = normalize(requested)
        if not found:
            raise ValueError(f'ilastik launcher is not executable: {requested}')
        return found
    candidates = [normalize(p) for name in ['run_ilastik.sh', 'ilastik', 'ilastik.exe']
                  if (p := shutil.which(name))]
    for root in [Path('/Applications'), Path.home()/'Applications', Path('/opt')]:
        if root.is_dir():
            candidates += [normalize(p) for p in root.glob('*ilastik*.app')]
            candidates += [normalize(p) for p in root.glob('ilastik*/run_ilastik.sh')]
    candidates = sorted({p for p in candidates if p}, key=str)
    if len(candidates) != 1:
        raise ValueError('Set ilastik.executable or ILASTIK_EXE to one ilastik launcher/app; '
                         f'found {len(candidates)} installations')
    return candidates[0]


def inspect_project(path, foreground_label=1, foreground_name='LYVE'):
    """Inspect HDF5 metadata without unpickling classifier objects."""
    def decode(v):
        return v.decode() if isinstance(v, bytes) else str(v)
    with h5py.File(path, 'r') as f:
        workflow = decode(f['workflowName'][()])
        if workflow != 'Pixel Classification':
            raise ValueError(f'Expected a Pixel Classification model, found {workflow}')
        group = f['PixelClassification']
        names = [decode(v) for v in group['LabelNames'][()]]
        forests = group.get('ClassifierForests')
        if forests is None or not any(k.startswith('Forest') for k in forests):
            raise ValueError('ilastik project has no saved trained classifier')
        known = [int(v) for v in forests['known_labels'][()]]
        if known != list(range(1, len(names)+1)):
            raise ValueError('ilastik classifier classes do not match the label names')
        if foreground_label not in known or names[foreground_label-1] != foreground_name:
            raise ValueError(f'Foreground class mismatch: saved labels are {names}')
        training = []
        for lane in f['Input Data/infos'].values():
            raw = lane['Raw Data']
            axes = json.loads(decode(raw['axistags'][()]))
            if [a['key'] for a in axes['axes']] != ['y', 'x']:
                raise ValueError('This backend requires a 2D single-channel training model')
            training.append(dict(nickname=decode(raw['nickname'][()]), shape=raw['shape'][()].tolist()))
        return dict(workflow=workflow, ilastik_version=decode(f['ilastikVersion'][()]),
                    label_names=names, allowed_labels=known, foreground_label=foreground_label,
                    foreground_name=foreground_name, training_images=training)


def preflight(config):
    launcher = find_launcher(config['executable'])
    project = Path(config['project'])
    if not project.is_file():
        raise ValueError(f'ilastik model not found: {project}')
    info = inspect_project(project, config['foreground_label'], config['foreground_name'])
    return dict(launcher=str(launcher), model=fingerprint(project), **info)


def unorient(array, side):
    if side == 'left': return array
    if side == 'right': return array[:, ::-1]
    if side == 'top': return array.T
    if side == 'bottom': return array[:, ::-1].T
    raise ValueError(side)


def mask_input(image, boundary, valid):
    if image.ndim != 2 or valid.shape != image.shape or boundary.shape != (image.shape[0],):
        raise ValueError('Boundary/image shapes disagree')
    if not np.isfinite(boundary).all():
        raise ValueError('Boundary must be finite')
    roi = (np.arange(image.shape[1])[None, :] > boundary[:, None]) & valid
    if not roi.any():
        raise ValueError('No retained corneal pixels beyond the boundary')
    return np.where(roi, image, 0).astype(image.dtype, copy=False), roi


def labels_to_mask(labels, roi, foreground_label, allowed_labels):
    if labels.shape != roi.shape or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError('ilastik labels must be an integer image matching the input shape')
    if not np.isin(labels, allowed_labels).all():
        raise ValueError(f'Unexpected ilastik labels: {np.unique(labels).tolist()}')
    return (labels == foreground_label) & roi


def segment(image, boundary, valid, pixel_um, side, config, runtime, folder):
    """Infer in acquisition orientation, then restore boundary-editor orientation."""
    if not np.isclose(pixel_um, config['expected_pixel_um'], rtol=1e-5):
        raise ValueError('Image resolution differs from the configured ilastik training resolution')
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    masked, roi = mask_input(image, boundary, valid)
    native = np.ascontiguousarray(unorient(masked, side))
    input_path = folder/'masked_lyve.tiff'
    output_path = folder/'labels.tiff'
    tifffile.imwrite(input_path, native, photometric='minisblack',
                     resolution=(10000/pixel_um,)*2, resolutionunit='CENTIMETER', metadata={'axes': 'YX'})
    command = [runtime['launcher'], '--headless', '--readonly',
        f'--project={config["project"]}', f'--logfile={folder / "internal.log"}',
        '--input_axes=yx', '--export_source=Simple Segmentation', '--output_format=tiff',
        f'--output_filename_format={output_path}', str(input_path)]
    env = os.environ.copy()
    for key in ['PYTHONPATH', 'PYTHONHOME', 'CONDA_PREFIX', 'CONDA_DEFAULT_ENV',
                'CONDA_PROMPT_MODIFIER', 'CONDA_EXE', 'CONDA_PYTHON_EXE', 'MPLBACKEND']:
        env.pop(key, None)
    env.update(LAZYFLOW_THREADS=str(config['num_threads']),
               LAZYFLOW_TOTAL_RAM_MB=str(config['memory_mb']), QT_QPA_PLATFORM='offscreen')
    (folder/'matplotlib').mkdir()
    env['MPLCONFIGDIR'] = str(folder/'matplotlib')
    record = dict(command=command, model=runtime['model'],
        model_classes=runtime['label_names'], foreground_label=config['foreground_label'],
        export_source='Simple Segmentation', input=fingerprint(input_path),
        orientation=side, inference_orientation='original acquisition', pixel_um=pixel_um,
        excluded_pixels_zeroed=True, post_inference_roi_clip=True, status='running')
    def save():
        (folder/'inference.json').write_text(json.dumps(record, indent=2)+'\n')
    save()
    try:
        print('  ilastik: predicting boundary-masked LYVE at native resolution', flush=True)
        with (folder/'console.log').open('w') as log:
            result = subprocess.run(command, cwd=Path(config['project']).parent,
                env=env, stdout=log, stderr=subprocess.STDOUT, timeout=config['timeout_seconds'], check=False)
        if result.returncode or not output_path.is_file():
            raise ValueError(f'ilastik failed (exit {result.returncode}); see {folder / "console.log"}')
        with tifffile.TiffFile(output_path) as tif:
            if len(tif.series) != 1:
                raise ValueError('Expected one ilastik label image')
            labels = tif.asarray()
        # ilastik may retain a singleton channel axis on its 2D TIFF export.
        if labels.ndim == 3 and labels.shape[-1] == 1:
            labels = labels[..., 0]
        if labels.shape != native.shape:
            raise ValueError('ilastik output shape differs from masked input')
        labels = orient(labels, side)
        signal = labels_to_mask(labels, roi, config['foreground_label'], runtime['allowed_labels'])
        if fingerprint(input_path)['sha256'] != record['input']['sha256']:
            raise ValueError('Masked input changed during ilastik inference')
        if fingerprint(Path(config['project']))['sha256'] != runtime['model']['sha256']:
            raise ValueError('ilastik model changed during inference')
        record.update(status='complete', output=fingerprint(output_path),
                      foreground_pixels=int(signal.sum()), retained_pixels=int(roi.sum()))
        save()
        return signal, np.zeros_like(signal), record
    except BaseException as exc:
        record.update(status='failed', error=str(exc)); save()
        raise
