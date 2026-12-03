from pathlib import Path
import json
from .pairing import PairingError

def load_config(path):
    path = Path(path).resolve()
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise PairingError(f'Cannot read configuration: {exc}') from exc
    allowed = {'input_dir', 'output_dir', 'recursive', 'pairs_file', 'analysis_mode', 'analysis_file'}
    if not isinstance(data, dict) or set(data) - allowed:
        raise PairingError('Unknown configuration field. Use input_dir, output_dir, recursive, pairs_file, analysis_mode, analysis_file.')
    for key in ['input_dir', 'output_dir']:
        if not isinstance(data.get(key), str) or not data[key]:
            raise PairingError(f'{key} must be a folder path.')
    recursive = data.get('recursive', False)
    if not isinstance(recursive, bool):
        raise PairingError('recursive must be true or false.')
    analysis_mode = data.get('analysis_mode', 'maximum_projection_2d')
    if analysis_mode != 'maximum_projection_2d':
        raise PairingError('analysis_mode must be maximum_projection_2d.')
    pair_file = data.get('pairs_file')
    if pair_file is not None and (not isinstance(pair_file, str) or not pair_file):
        raise PairingError('pairs_file must be a path or null.')
    def resolve(value):
        return (path.parent / value).resolve()
    inputs, outputs = resolve(data['input_dir']), resolve(data['output_dir'])
    if inputs == outputs or inputs in outputs.parents or outputs in inputs.parents:
        raise PairingError('Input and output folders must be separate, not nested.')
    analysis_file = data.get('analysis_file')
    if analysis_file is not None and (not isinstance(analysis_file, str) or not analysis_file):
        raise PairingError('analysis_file must be a path or null.')
    return {'input_dir': inputs, 'output_dir': outputs, 'recursive': recursive,
            'pairs_file': resolve(pair_file) if pair_file else None, 'analysis_mode': analysis_mode,
            'analysis_file': resolve(analysis_file) if analysis_file else None}
