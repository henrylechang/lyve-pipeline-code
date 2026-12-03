#!/usr/bin/env python3
"""Run the example, review boundaries, or restart from a saved mask checkpoint."""
import argparse
import json
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=root/'config.json')
    parser.add_argument('--analysis', type=Path, help='Override the analysis JSON.')
    parser.add_argument('--run-name', help='Name for a new run; existing runs are never overwritten.')
    parser.add_argument('--use-saved-boundaries', action='store_true')
    parser.add_argument('--skeleton-from', type=Path,
                        help='Completed backups/runs/<name> directory. Skip inference and mask cleanup.')
    args = parser.parse_args()
    from lyve_pipeline.config import load_config
    from lyve_pipeline.pairing import ImagePair, discover_pairs, explicit_pairs
    from lyve_pipeline.analysis import run_analysis
    config = load_config(args.config)
    analysis = args.analysis or config['analysis_file']
    if analysis is None or not analysis.is_file():
        raise ValueError('Analysis settings are missing. With access to the private repository, '
                         'run: git submodule update --init private')
    if args.skeleton_from:
        source = json.loads((args.skeleton_from/'input_manifest.json').read_text())
        pairs = [ImagePair(row['sample_id'], Path(row['brightfield']['path']), Path(row['lyve']['path']))
                 for row in source['pairs']]
        config['input_dir'] = Path(source['input_dir'])
    else:
        pairs = explicit_pairs(config['input_dir'],config['pairs_file']) if config['pairs_file'] else discover_pairs(config['input_dir'],config['recursive'])
    if args.skeleton_from or args.use_saved_boundaries:
        result = run_analysis(pairs,config,analysis,args.run_name,args.skeleton_from)
    else:
        from lyve_pipeline.annotation import draw_boundaries
        result = draw_boundaries(pairs,config,analysis,
            analyze=lambda reviewed: run_analysis(pairs,config,reviewed,args.run_name))
    if result:
        print(f'Saved PDF and Excel: {result}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, ModuleNotFoundError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        raise SystemExit(2)
    except KeyboardInterrupt:
        raise SystemExit(130)
