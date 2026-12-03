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
    paths = {}
    for key in ('input_dir', 'output_dir', 'pairs_file', 'analysis_file'):
        value = data.get(key)
        required = key in ('input_dir', 'output_dir')
        if (required or value is not None) and (not isinstance(value, str) or not value):
            raise PairingError(f'{key} must be ' + ('a folder path.' if required else 'a path or null.'))
        paths[key] = (path.parent / value).resolve() if value is not None else None
    inputs, outputs = paths['input_dir'], paths['output_dir']
    if inputs == outputs or inputs in outputs.parents or outputs in inputs.parents:
        raise PairingError('Input and output folders must be separate, not nested.')
    recursive = data.get('recursive', False)
    if not isinstance(recursive, bool):
        raise PairingError('recursive must be true or false.')
    analysis_mode = data.get('analysis_mode', 'maximum_projection_2d')
    if analysis_mode != 'maximum_projection_2d':
        raise PairingError('analysis_mode must be maximum_projection_2d.')
    return paths | {'recursive': recursive, 'analysis_mode': analysis_mode}
