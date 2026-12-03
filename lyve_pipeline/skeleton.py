"""Skeleton method configuration and measurement."""
import importlib.metadata
import numpy as np


def resolve_settings(given, default_spur=0):
    if not isinstance(given, dict):
        raise ValueError('Skeleton settings must be an object')
    method = given.get('method', 'teasar')
    if method == 'teasar':
        defaults = dict(method='teasar', scale=3., const_um=10.,
                        preserve_boundary_contacts=False, boundary_tolerance_um=2.,
                        boundary_min_contact_um=5., min_component_length_um=0.)
    else:
        raise ValueError('Unknown skeleton method')
    if set(given) - set(defaults):
        raise ValueError('Unknown skeleton setting for selected method')
    config = defaults | given
    for key, value in config.items():
        if key == 'method':
            continue
        if key == 'preserve_boundary_contacts':
            if type(value) is not bool:
                raise ValueError('skeleton.preserve_boundary_contacts must be true or false')
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
            raise ValueError(f'skeleton.{key} must be finite and nonnegative')
    if method == 'teasar' and config['scale'] <= 0:
        raise ValueError('skeleton.scale must be positive')
    if method == 'teasar' and (config['boundary_tolerance_um'] <= 0 or config['boundary_min_contact_um'] <= 0):
        raise ValueError('Boundary contact distances must be positive')
    return config


def preflight(config):
    if config['method'] == 'teasar':
        if importlib.metadata.version('kimimaro') != '5.9.0':
            raise ValueError('Approved TEASAR requires kimimaro==5.9.0; install requirements-lock.txt')
        from . import teasar_backend  # Fail before running ilastik if imports are broken.


def compute(mask, px, config, boundary=None):
    preflight(config)
    if config['method'] == 'teasar':
        from .teasar_backend import extract
        preserve = config.get('preserve_boundary_contacts', False)
        if preserve and boundary is None:
            raise ValueError('Boundary-contact preservation requires the drawn boundary')
        raster, graph, stats = extract(mask, px, dict(scale=config['scale'], const=config['const_um']),
            boundary=boundary if preserve else None,
            contact_tolerance_um=config.get('boundary_tolerance_um', 2.),
            min_contact_um=config.get('boundary_min_contact_um', 5.))
        # Filter whole graph components after TEASAR and its boundary additions.
        # Recount all length/topology measurements from the retained graph.
        from .skeleton_cleanup import remove_short_components
        graph, cleaned_stats = remove_short_components(graph, px, config.get('min_component_length_um', 0.))
        stats.update(cleaned_stats)
        raster = np.zeros_like(mask)
        vertices = graph['vertices_yx_pixels']
        raster[vertices[:, 0], vertices[:, 1]] = True
        return raster, {'skeleton_' + key: value for key, value in graph.items()}, {
            'skeleton_method': 'teasar', 'skeleton_length_definition': 'tree_centerline_graph_edges',
            'skeleton_length_mm': stats['length_mm'], 'skeleton_endpoints': stats['endpoints'],
            'skeleton_components': stats['components'], 'branch_point_count': stats['junction_vertices'],
            'branch_count': stats['branches'],
            'skeleton_cleanup': stats['cleanup'],
            'boundary_contact_targets': stats.get('boundary_contact_targets', 0),
            'baseline_edges_preserved': stats.get('baseline_edges_preserved', True)}
