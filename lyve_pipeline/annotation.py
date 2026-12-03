"""Local brightfield boundary editor; registration and downstream steps are automatic."""
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import secrets
import re
import mimetypes
import threading
from urllib.parse import unquote
import webbrowser
import numpy as np
from PIL import Image
from .analysis import load_analysis, write_json
from .image_reader import read_image
from .geometry import orient, boundary_context, infer_side, sample_brightfield, whole_brightfield_view
from .reporting import gray
from .drawing_store import atomic_json, dataset_key, restore_draft, save_draft
from .boundary import boundary_geometry


def validate_curves(curves, frames):
    if not isinstance(curves, dict) or set(curves) != {f['sample_id'] for f in frames}:
        raise ValueError('Draw a boundary for every sample')
    for f in frames:
        points = np.asarray(curves[f['sample_id']], dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
            raise ValueError(f"{f['sample_id']}: add at least two boundary points")
        if np.any(np.diff(points[:, 0]) <= 0):
            raise ValueError('Boundary points must increase along the limbus')
        extension=f.get('boundary_extension_max_um',0)
        if points[0, 0] > extension or f['roi_height_um']-points[-1, 0] > extension:
            raise ValueError(f"{f['sample_id']}: extend the curve to the top and bottom edges of the zoomed ROI")
        spline,_,_=boundary_geometry(points,f['roi_height_um'],extension)
        curve = spline(np.linspace(0, f['roi_height_um'], 2000))
        if np.any(curve <= 0) or np.any(curve >= f['roi_width_um']):
            raise ValueError(f"{f['sample_id']}: the boundary must stay inside the ROI")


def make_handler(state, folder, token):
    prefix = '/' + token + '/'
    state.setdefault('phase', 'drawing')

    def status_document():
        result = {'phase': state['phase'], 'saved_path': str(folder / 'draft_boundaries.json'),
                  'message': state.get('message', '')}
        if state['phase'] == 'drawing' and state.get('curves'):
            issues = []
            for frame in state['frames']:
                key = frame['sample_id']
                try:
                    validate_curves({key: state['curves'][key]}, [frame])
                except ValueError as exc:
                    issues.append({'sample_id': key, 'message': str(exc)})
            result.update(issues=issues, draft_saved=True)
        if state.get('result_dir'):
            result.update(result_dir=str(state['result_dir']), review_url=prefix + 'results/Review.pdf',
                          workbook_url=prefix + 'results/Measurements.xlsx')
        return result

    def update_status(phase, message):
        state['phase'], state['message'] = phase, message
        atomic_json(folder / 'analysis_status.json', status_document())

    def analyze_saved():
        try:
            result = state['analyze'](folder / 'reviewed_analysis.json')
            state['result_dir'] = Path(result).resolve()
            update_status('complete', 'Analysis complete. Your boundaries and results are saved.')
            print(f'Analysis complete: {result}', flush=True)
        except Exception as exc:
            update_status('failed', f'Boundaries are saved, but analysis failed: {exc}')
            print(state['message'], flush=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, data, content_type, status=200):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if not self.path.startswith(prefix):
                self.send_error(404)
                return
            route = self.path[len(prefix):].split('?')[0]
            if route == '':
                self.respond(Path(__file__).with_name('boundary_editor.html').read_bytes(), 'text/html; charset=utf-8')
            elif route == 'data':
                self.respond(json.dumps(state['frames']).encode(), 'application/json')
            elif route == 'status':
                self.respond(json.dumps(status_document()).encode(), 'application/json')
            elif route.startswith('results/') and state.get('result_dir'):
                root = state['result_dir']
                file = (root / unquote(route[len('results/'):])).resolve()
                if root in file.parents and file.is_file():
                    self.respond(file.read_bytes(), mimetypes.guess_type(str(file))[0] or 'application/octet-stream')
                else:
                    self.send_error(404)
            elif re.fullmatch(r'image/(?:roi_|lyve_|whole_)?\d+\.png', route):
                image = folder / route.replace('/', '_')
                if image.exists():
                    self.respond(image.read_bytes(), 'image/png')
                else:
                    self.send_error(404)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path not in [prefix + 'save', prefix + 'draft', prefix + 'close'] or self.headers.get('Content-Type') != 'application/json':
                self.send_error(404)
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if length <= 0 or length > 5_000_000:
                    raise ValueError('Invalid request size')
                curves = json.loads(self.rfile.read(length))
                if self.path == prefix + 'close':
                    if state['phase'] == 'analyzing':
                        raise ValueError('Analysis is still running')
                    state['closed'] = True
                    self.respond(b'{"closed":true}', 'application/json')
                    return
                if state['phase'] in ['analyzing', 'complete']:
                    self.respond(json.dumps({'error': 'This analysis has already started; your saved boundaries are protected.'}).encode(), 'application/json', 409)
                    return
                document = save_draft(state, folder, curves)
                curves = document['curves']
                if self.path == prefix + 'draft':
                    self.respond(json.dumps({'saved': True, 'saved_path': str(folder / 'draft_boundaries.json'),
                                             'updated_utc': document['updated_utc']}).encode(), 'application/json')
                    return
                issues = []
                for frame in state['frames']:
                    key = frame['sample_id']
                    try:
                        validate_curves({key: curves[key]}, [frame])
                    except ValueError as exc:
                        issues.append({'sample_id': key, 'message': str(exc)})
                if issues:
                    update_status('drawing', 'All drawings are saved. Finish the listed boundaries before analysis.')
                    self.respond(json.dumps({'saved': True, 'error': state['message'], 'issues': issues,
                                             'saved_path': str(folder / 'draft_boundaries.json')}).encode(), 'application/json', 422)
                    return
                for key, points in curves.items():
                    changed = points != state['settings']['samples'][key].get('boundary_points_um')
                    state['settings']['samples'][key]['boundary_points_um'] = points
                    if changed:
                        state['settings']['samples'][key]['boundary_origin'] = 'manual brightfield drawing'
                atomic_json(folder / 'reviewed_analysis.json', state['settings'])
                state['done'] = True
                update_status('analyzing' if state.get('analyze') else 'saved', 'Boundaries saved. Analysis is running.' if state.get('analyze') else 'Boundaries saved.')
                if state.get('analyze'):
                    state['worker'] = threading.Thread(target=analyze_saved, daemon=True)
                    state['worker'].start()
                self.respond(json.dumps({'saved': True, 'phase': state['phase'],
                                         'saved_path': str(folder / 'reviewed_analysis.json')}).encode(), 'application/json')
            except (ValueError, TypeError, OSError) as exc:
                self.respond(json.dumps({'error': str(exc), 'saved': False}).encode(), 'application/json', 400)

    return Handler


def build_drawing_frame(bf, bm, lv, lm, sample, settings, folder, index, sample_id):
    """Export calibrated quadrant context, whole tissue, and both zoom channels."""
    px = lm['pixel_um'][0] * settings['analysis_stride']
    if sample['limbus_side'] == 'auto':
        sample['limbus_side'] = infer_side(bf, bm, lm, lv.shape, px, settings['brightfield_stride'])
    side = sample['limbus_side']
    ctx, u, v = boundary_context(bf, bm, lm, side, lv.shape, px,
                                 settings['brightfield_stride'], settings['boundary'])
    lyve = orient(lv, side)
    yy, xx = np.indices(lyve.shape)
    registered = sample_brightfield(bf, bm, lm, side, lv.shape, px, xx * px, yy * px,
                                    settings['brightfield_stride'])
    whole, whole_coords = whole_brightfield_view(bf, bm, lm, side, lv.shape, px,
                                                settings['brightfield_stride'])
    for name, array, limits in [('', ctx, settings['display']['brightfield']),
                                ('roi_', registered, settings['display']['brightfield']),
                                ('lyve_', lyve, settings['display']['lyve']),
                                ('whole_', whole, settings['display']['brightfield'])]:
        Image.fromarray(gray(array, limits)).save(folder / f'image_{name}{index}.png')
    h, w = lyve.shape
    return {'sample_id': sample_id, 'image': f'image/{index}.png',
            'u0': float(u[0]), 'v0': float(v[0]), 'step': float(u[1] - u[0]),
            'roi_width_um': (w - 1) * px, 'roi_height_um': (h - 1) * px,
            'zoom': {'image': f'image/roi_{index}.png', 'lyve_image': f'image/lyve_{index}.png',
                     'u0': 0., 'v0': 0., 'step': px, 'width': w, 'height': h},
            'whole': {'image': f'image/whole_{index}.png', **whole_coords},
            'points': sample.get('boundary_points_um', []),
            'boundary_extension_max_um': sample.get('boundary_extension_max_um',0)}


def draw_boundaries(pairs, config, analysis_file, analyze=None):
    settings = load_analysis(analysis_file, [p.sample_id for p in pairs])
    if settings['segmentation_backend'] == 'ilastik':
        from .ilastik_backend import preflight
        preflight(settings['ilastik'])
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    storage = config['output_dir'].parent / 'backups'
    folder = storage / 'boundary_drawings' / stamp
    folder.mkdir(parents=True)
    frames = []
    for i, pair in enumerate(pairs):
        print(f'Preparing brightfield drawing: {pair.sample_id}', flush=True)
        bf, _, bm = read_image(pair.brightfield, settings['brightfield_stride'], role='brightfield')
        lv, _, lm = read_image(pair.lyve, settings['analysis_stride'], settings['lyve_channel'])
        sample = settings['samples'][pair.sample_id]
        frames.append(build_drawing_frame(bf, bm, lv, lm, sample, settings, folder, i, pair.sample_id))
    key = dataset_key(pairs, settings)
    draft_path = storage / 'boundary_drafts' / (key + '.json')
    restored = restore_draft(draft_path, key, [f['sample_id'] for f in frames])
    if restored is not None:
        for frame in frames:
            frame['points'] = restored[frame['sample_id']]
        print('Restored your saved boundary drafts.', flush=True)
    write_json(folder / 'frames.json', frames)
    state = {'frames': frames, 'settings': settings, 'done': False, 'closed': False,
             'dataset_key': key, 'draft_path': draft_path, 'analyze': analyze}
    if restored is not None:
        save_draft(state, folder, restored)
    token = secrets.token_urlsafe(24)
    server = HTTPServer(('127.0.0.1', 0), make_handler(state, folder, token))
    server.timeout = .5
    url = f'http://127.0.0.1:{server.server_port}/{token}/'
    print(f'Draw boundaries in your browser: {url}', flush=True)
    webbrowser.open(url)
    try:
        while not state['closed'] and not (state['done'] and analyze is None):
            server.handle_request()
    finally:
        server.server_close()
    print(f"Saved drawings: {folder}", flush=True)
    return state.get('result_dir') if analyze is not None else folder / 'reviewed_analysis.json'
