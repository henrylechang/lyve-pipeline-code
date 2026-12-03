"""Paired TIFFs -> boundary -> ilastik -> mask cleanup -> TEASAR -> PDF/Excel."""
from datetime import datetime, timezone
from collections import Counter
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import numpy as np
from .image_reader import read_image
from .geometry import orient, sample_brightfield, infer_side
from .measurement import measure, boundary_arc_length_mm
from .reporting import review_panels, write_pdf, write_workbook, sample_day
from .manifest import prepare_run, fingerprint
from .boundary import boundary_geometry

BOUNDARY_DEFAULTS = dict(context_step_um=5, context_margin_um=1800,
                         pigment_intensity_max=210, search_inward_um=800)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def load_analysis(path, sample_ids):
    from .frozen_profile import expand_profile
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
    for key, defaults in [('boundary', BOUNDARY_DEFAULTS)]:
        given = settings.get(key, {})
        if set(given) - set(defaults):
            raise ValueError(f'Unknown {key} parameter')
        settings[key] = defaults | given
        for k, v in settings[key].items():
            values = v if isinstance(v, list) else [v]
            if not values or not all(isinstance(x, (int, float)) and np.isfinite(x) and x >= 0 for x in values):
                raise ValueError(f'Invalid {key}.{k}')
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
    if settings['segmentation_backend'] == 'ilastik':
        from .ilastik_backend import resolve_settings
        settings['ilastik'] = resolve_settings(settings.get('ilastik', {}))
        if settings['analysis_stride'] != 1:
            raise ValueError('ilastik requires analysis_stride=1 to preserve the model training resolution')
    from .skeleton import resolve_settings
    settings['skeleton'] = resolve_settings(settings.get('skeleton', {}))
    from .mask_cleanup import validate_settings
    settings['cleanup'] = validate_settings(settings.get('cleanup', {}))
    return settings



def analyze_pair(pair, settings, runtime, inference_config, work):
    """Run approved pixel operations and save the mask checkpoint before TEASAR."""
    sample = settings['samples'][pair.sample_id]
    bf, _, bm = read_image(pair.brightfield, settings['brightfield_stride'], role='brightfield')
    lv, valid, lm = read_image(pair.lyve, settings['analysis_stride'], settings['lyve_channel'])
    if str(lv.dtype) != settings['expected_lyve_dtype']:
        raise ValueError(f'{pair.sample_id}: LYVE dtype differs from the configured intensity scale')
    px = lm['pixel_um'][0] * settings['analysis_stride']
    side = sample['limbus_side']
    if side == 'auto':
        side = infer_side(bf, bm, lm, lv.shape, px, settings['brightfield_stride'])
    lyve, valid = orient(lv, side), orient(valid, side)
    h, w = lyve.shape
    yy, xx = np.indices(lyve.shape)
    aligned = sample_brightfield(bf, bm, lm, side, lv.shape, px,
                                xx * px, yy * px, settings['brightfield_stride'])
    points = np.asarray(sample['boundary_points_um'], dtype=float)
    extension = sample.get('boundary_extension_max_um', 0)
    spline, _, extension_record = boundary_geometry(points, (h-1)*px, extension)
    boundary = spline(np.arange(h)*px) / px
    if np.any(boundary <= 0) or np.any(boundary >= w-1) or not np.isfinite(boundary).all():
        raise ValueError('Boundary must remain inside the image')
    from .ilastik_backend import segment
    signal, fill, inference = segment(lyve, boundary, valid, px, side,
                                     inference_config, runtime, work/pair.sample_id)
    cleanup = {'enabled': False}
    if settings['cleanup']['enabled']:
        from .mask_cleanup import clean_mask
        cornea = (np.arange(w)[None, :] > boundary[:, None]) & valid
        signal, _, cleanup = clean_mask((signal | fill) & cornea, cornea, px, settings['cleanup'])
        cleanup['decision_counts'] = dict(Counter(c['decision'] for c in cleanup.pop('components')))
        fill = np.zeros_like(signal)
    record = dict(orientation=side, shape=list(lyve.shape), pixel_um=px,
                  boundary_extension=extension_record, inference=inference, cleanup=cleanup)
    data = dict(mask=(signal | fill) & valid & (np.arange(w)[None, :] > boundary[:, None]),
                boundary=boundary, pixel_um=np.asarray(px), valid=valid,
                brightfield=aligned, lyve=lyve,
                boundary_length_mm=np.asarray(boundary_arc_length_mm(points, (h-1)*px, extension)))
    return quantify_cached(pair.sample_id, data, settings, record, work)


def quantify_cached(sample_id, data, settings, record, work):
    """The restart point: only skeletonization, measurements and reporting run."""
    px = float(data['pixel_um'])
    mask, boundary = data['mask'], data['boundary']
    if 'array_sha256' in record:
        expected = record['array_sha256']['vessels']
        if hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest() != expected:
            raise ValueError(f'Cached mask differs from its completed run: {sample_id}')
    cache = work.parent/'skeleton_inputs'
    cache.mkdir(exist_ok=True)
    cache_path = cache/f'{sample_id}.npz'
    np.savez_compressed(cache_path, **data)
    stats, masks = measure(mask, np.zeros_like(mask), boundary, data['valid'], px,
        boundary_length_mm=float(data['boundary_length_mm']),
        skeleton_settings=settings['skeleton'])
    sample = settings['samples'][sample_id]
    row = dict(sample_id=sample_id, day=sample_day(sample_id), mouse=sample['mouse'], eye=sample['eye'],
               condition=sample['condition'], **stats, analysis_pixel_um=px,
               segmentation_backend=settings['segmentation_backend'])
    # Small exact fingerprints replace large exported masks/graphs.
    hashes = {k: hashlib.sha256(np.ascontiguousarray(masks[k]).tobytes()).hexdigest()
              for k in ('vessels', 'skeleton', 'skeleton_vertices_yx_pixels', 'skeleton_edges')
              if k in masks}
    record = copy.deepcopy(record)
    record.update(array_sha256=hashes,
                  boundary_contact_targets=stats.get('boundary_contact_targets', 0),
                  baseline_edges_preserved=stats.get('baseline_edges_preserved', True),
                  skeleton_cleanup=stats.get('skeleton_cleanup', {}),
                  skeleton_input=fingerprint(cache_path),
                  inference_images_discarded_after_success=True)
    return row, review_panels(data['brightfield'], data['lyve'], masks, px, settings['display']), record


def save_run_record(folder, pairs, config, settings, manifest):
    """Keep repeat settings, source and hashes outside the final output folder."""
    source = Path(__file__).parent
    root = source.parent
    saved_settings = copy.deepcopy(settings)
    if settings.get('segmentation_profile'):
        # A relative frozen model path works with both current and archived source.
        model = Path(settings['ilastik']['project'])
        saved_settings['ilastik']['project'] = str(model.relative_to(root))
    write_json(folder/'settings.json', saved_settings)
    write_json(folder/'pairs.json', [dict(sample_id=p.sample_id,
        brightfield=str(p.brightfield.relative_to(config['input_dir'])),
        lyve=str(p.lyve.relative_to(config['input_dir']))) for p in pairs])
    write_json(folder/'reproduce.json', dict(input_dir=str(config['input_dir']),
        output_dir=str(config['output_dir']), pairs_file='pairs.json', analysis_file='settings.json',
        recursive=False, analysis_mode=config['analysis_mode']))
    snapshot = folder/'source'
    snapshot.mkdir()
    files = [p for p in source.iterdir() if p.suffix in ('.py', '.html')]
    files += [root/name for name in ('run_pipeline.py', 'requirements.txt', 'SOURCES.md', 'README.md')]
    if settings.get('segmentation_profile'):
        files += [root/settings['segmentation_profile']['path'], Path(settings['ilastik']['project'])]
    for p in files:
        destination = snapshot/p.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, destination)
    shutil.copyfile(root/'requirements.txt', folder/'requirements.txt')
    manifest['source_sha256'] = {str(p.relative_to(root)): fingerprint(p)['sha256'] for p in files}
    manifest['environment'] = dict(python=platform.python_version(), packages={
        p: importlib.metadata.version(p) for p in ('numpy', 'scipy', 'imagecodecs',
            'scikit-image', 'tifffile', 'Pillow', 'h5py', 'kimimaro', 'reportlab', 'openpyxl')})


def run_analysis(pairs, config, analysis_file, run_name=None, skeleton_from=None):
    settings = load_analysis(analysis_file, [p.sample_id for p in pairs])
    from .skeleton import preflight as skeleton_preflight
    # Fail before inference if saved curves or a reporting dependency is missing.
    missing = [s for s, v in settings['samples'].items() if not v.get('boundary_points_um')]
    if missing:
        raise ValueError('Draw boundaries first. Missing boundaries: ' + ', '.join(missing))
    skeleton_preflight(settings['skeleton'])
    # Import reporting dependencies before any expensive inference.
    import openpyxl
    runtime = None
    source_manifest = None
    if skeleton_from is not None:
        skeleton_from = Path(skeleton_from).resolve()
        source_manifest = json.loads((skeleton_from/'input_manifest.json').read_text())
        if source_manifest['status'] != 'complete':
            raise ValueError('Skeleton-only restart requires a completed source run')
        original = load_analysis(skeleton_from/'settings.json', [p.sample_id for p in pairs])
        unchanged = lambda s: {k:v for k,v in s.items() if k not in ('skeleton', 'display')}
        if unchanged(original) != unchanged(settings):
            raise ValueError('Skeleton-only restart permits only skeleton/display changes; saved mask settings and boundaries must match')
        for pair in pairs:
            path = skeleton_from/'skeleton_inputs'/f'{pair.sample_id}.npz'
            if fingerprint(path)['sha256'] != source_manifest['samples'][pair.sample_id]['skeleton_input']['sha256']:
                raise ValueError(f'Cached skeleton input changed: {pair.sample_id}')
    else:
        from .ilastik_backend import preflight
        runtime = preflight(settings['ilastik'])
    run_name = run_name or datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%S_%fZ')
    destination = config['output_dir']/run_name
    if destination.exists():
        raise ValueError(f'Run already exists; use a new run name: {destination}')
    records = config['output_dir'].parent/'backups'/'runs'
    if source_manifest is None:
        manifest_path = prepare_run(pairs, config | {'output_dir': records}, run_name)
    else:
        from .pairing import validate_id
        from . import __version__
        validate_id(run_name)
        folder = records/run_name
        folder.mkdir(parents=True, exist_ok=False)
        manifest_path = folder/'input_manifest.json'
        reused = {k:copy.deepcopy(source_manifest[k]) for k in ('pairs','input_dir','ilastik')}
        reused.update(pipeline_version=__version__, created_utc=datetime.now(timezone.utc).isoformat(),
                      mode='skeleton_only', reused_run=fingerprint(skeleton_from/'input_manifest.json'))
        write_json(manifest_path, reused)
    folder = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    manifest.update(status='running', analysis_run=True, output_dir=str(destination), samples={})
    manifest.pop('next_stages', None)
    manifest['validation_scope'] = 'Input/model hashes, calibrated image geometry and frozen processing; inspect the final review PDF.'
    work = folder/'work'
    work.mkdir()
    final = work/'final'
    final.mkdir()
    rows, items = [], []
    try:
        save_run_record(folder, pairs, config, settings, manifest)
        inference_config = None
        if runtime:
            model_copy = work/'LYVE.ilp'
            shutil.copyfile(settings['ilastik']['project'], model_copy)
            if fingerprint(model_copy)['sha256'] != runtime['model']['sha256']:
                raise ValueError('Model changed while preparing the run')
            inference_config = settings['ilastik'] | {'project': str(model_copy.resolve())}
            manifest['ilastik'] = runtime
        write_json(manifest_path, manifest)
        for pair in pairs:
            print(f'Processing {pair.sample_id}', flush=True)
            if source_manifest is None:
                row, panels, record = analyze_pair(pair, settings, runtime, inference_config, work)
            else:
                with np.load(skeleton_from/'skeleton_inputs'/f'{pair.sample_id}.npz', allow_pickle=False) as saved:
                    data = {name:saved[name] for name in saved.files}
                record = source_manifest['samples'][pair.sample_id]
                if fingerprint(skeleton_from/'skeleton_inputs'/f'{pair.sample_id}.npz')['sha256'] != record['skeleton_input']['sha256']:
                    raise ValueError(f'Cached skeleton input changed while loading: {pair.sample_id}')
                row, panels, record = quantify_cached(pair.sample_id, data, settings, record, work)
            rows.append(row)
            items.append((row, panels))
            manifest['samples'][pair.sample_id] = record
            write_json(manifest_path, manifest)
        if runtime and fingerprint(Path(settings['ilastik']['project']))['sha256'] != runtime['model']['sha256']:
            raise ValueError('The source ilastik project changed during this run')
        for record in manifest['pairs'] if source_manifest is None else []:
            for role in ('brightfield', 'lyve'):
                expected = record[role]
                if fingerprint(Path(expected['path']))['sha256'] != expected['sha256']:
                    raise ValueError('An input changed during analysis')
        write_json(folder/'measurements.json', rows)
        write_pdf(final/'Review.pdf', items)
        write_workbook(final/'Measurements.xlsx', rows)
        manifest['outputs'] = {p.name: fingerprint(p)['sha256'] for p in final.iterdir()}
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Reserve the new result directory; never overwrite an existing run.
        destination.mkdir()
        for p in final.iterdir():
            shutil.move(str(p), destination/p.name)
        manifest.update(status='complete', completed_utc=datetime.now(timezone.utc).isoformat(),
                        sample_count=len(rows))
        shutil.rmtree(work)
    except BaseException as exc:
        manifest.update(status='failed', error=str(exc))
        write_json(manifest_path, manifest)
        raise
    write_json(manifest_path, manifest)
    return destination
