"""TEASAR skeletons, boundary contacts, component cleanup and branch measurements."""
import importlib.metadata
import kimimaro
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


COMMON = dict(pdrf_scale=100000, pdrf_exponent=4,
              soma_detection_threshold=1e9, soma_acceptance_threshold=1e9,
              soma_invalidation_scale=1, soma_invalidation_const=0, max_paths=None)
OPTIONS = dict(dust_threshold=0, fix_branching=True, fix_borders=False,
               fill_holes=False, fix_avocados=False, progress=False, parallel=1,
               in_place=False)


def resolve_settings(given):
    if not isinstance(given, dict):
        raise ValueError('Skeleton settings must be an object')
    if given.get('method', 'teasar') != 'teasar':
        raise ValueError('Unknown skeleton method')
    defaults = dict(method='teasar', scale=3., const_um=10.,
                    preserve_boundary_contacts=False, boundary_tolerance_um=2.,
                    boundary_min_contact_um=5., min_component_length_um=0.)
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
    if config['scale'] <= 0:
        raise ValueError('skeleton.scale must be positive')
    if config['boundary_tolerance_um'] <= 0 or config['boundary_min_contact_um'] <= 0:
        raise ValueError('Boundary contact distances must be positive')
    return config


def preflight(config):
    if importlib.metadata.version('kimimaro') != '5.9.0':
        raise ValueError('Approved TEASAR requires kimimaro==5.9.0; install requirements.txt')


def compute(mask, px, config, boundary=None):
    preflight(config)
    preserve = config.get('preserve_boundary_contacts', False)
    if preserve and boundary is None:
        raise ValueError('Boundary-contact preservation requires the drawn boundary')
    raster, graph, stats = extract(mask, px, dict(scale=config['scale'], const=config['const_um']),
        boundary=boundary if preserve else None,
        contact_tolerance_um=config.get('boundary_tolerance_um', 2.),
        min_contact_um=config.get('boundary_min_contact_um', 5.),
        min_component_length_um=config.get('min_component_length_um', 0.))
    return raster, {'skeleton_' + key: value for key, value in graph.items()}, {
        'skeleton_method': 'teasar', 'skeleton_length_definition': 'tree_centerline_graph_edges',
        'skeleton_length_mm': stats['length_mm'], 'skeleton_endpoints': stats['endpoints'],
        'skeleton_components': stats['components'], 'branch_point_count': stats['junction_vertices'],
        'branch_count': stats['branches'], 'skeleton_cleanup': stats['cleanup'],
        'boundary_contact_targets': stats.get('boundary_contact_targets', 0),
        'baseline_edges_preserved': stats.get('baseline_edges_preserved', True)}


def extract(mask, px, profile, *, boundary=None, contact_tolerance_um=2., min_contact_um=5.,
            min_component_length_um=0.):
    """Physical axes follow input order: row (Y), column (X), singleton Z."""
    labels = mask.astype('uint8')
    graphs = kimimaro.skeletonize(labels, teasar_params=COMMON | profile,
                                anisotropy=(px, px, px), **OPTIONS)
    vertices, edges, radii = _combine_graphs(graphs, px)
    targets = []
    if boundary is not None:
        targets = boundary_targets(mask, np.asarray(boundary), px, vertices,
                                   contact_tolerance_um, min_contact_um, radius_um=radii)
        if targets:
            original_edges = _edge_coordinates(vertices, edges)
            graphs = kimimaro.skeletonize(labels, teasar_params=COMMON | profile,
                anisotropy=(px, px, px), extra_targets_after=targets, **OPTIONS)
            vertices, edges, radii = _combine_graphs(graphs, px)
            if not original_edges <= _edge_coordinates(vertices, edges):
                raise ValueError('Boundary extension changed an existing TEASAR path')
    if not np.array_equal(labels, mask):
        raise ValueError('Library modified its input mask')
    if not mask[vertices[:, 0], vertices[:, 1]].all():
        raise ValueError('Centerline left approved vessel mask')
    delta = vertices[edges[:, 1]] - vertices[edges[:, 0]]
    if len(delta) and np.max(np.abs(delta)) > 1:
        raise ValueError('Unexpected non-adjacent graph edge')
    graph, stats = remove_short_components(dict(vertices_yx_pixels=vertices, edges=edges, radius_um=radii),
                                          px, min_component_length_um)
    count = stats['cleanup']['input_components']
    mask_count = ndi.label(mask, np.ones((3, 3)))[1]
    if count != mask_count:
        raise ValueError(f'Component loss/split: {mask_count} input, {count} output')
    cycles = len(edges) - len(vertices) + count
    if cycles:
        raise ValueError('Unexpected cycle in TEASAR tree')
    stats['cycles'] = int(cycles)
    if boundary is not None:
        stats['boundary_contact_targets'] = len(targets)
        stats['baseline_edges_preserved'] = True
    raster = np.zeros_like(mask)
    vertices = graph['vertices_yx_pixels']
    raster[vertices[:, 0], vertices[:, 1]] = True
    return raster, graph, stats


def boundary_targets(mask, boundary, px, vertices, tolerance_um=2., min_contact_um=5.,
                     *, radius_um=None):
    """At most one boundary target per component not already reached by its tree.

    The inward band is measured along image columns. Contact span follows the
    drawn curve. Skip a component if the local vessel radius around any original
    tree vertex reaches that band. Otherwise use its broadest qualifying contact
    (first along the curve breaks ties). Radii are Kimimaro's native distance to
    the mask background, in micrometers; omitted radii mean zero-width vertices.
    Each connected component is handled separately; no gap is filled.
    """
    height, width = mask.shape
    if (boundary.shape != (height,) or not np.isfinite(boundary).all()
            or np.any(boundary < 0) or np.any(boundary >= width - 1)):
        raise ValueError('Boundary targets require a finite curve inside the image')

    rows = np.arange(height)
    first_column = np.floor(boundary).astype(int) + 1
    offsets = np.arange(int(np.ceil(tolerance_um / px)) + 1)
    columns = first_column[:, None] + offsets[None, :]
    inside_band = (columns < width) & ((columns - boundary[:, None]) * px <= tolerance_um)
    labels, _ = ndi.label(mask, np.ones((3, 3), bool))
    band_labels = np.where(inside_band, labels[rows[:, None], np.minimum(columns, width - 1)], 0)
    arc = np.r_[0., np.cumsum(np.hypot(np.diff(boundary), 1) * px)]
    vertex_rows, vertex_columns = vertices.T
    radii = np.zeros(len(vertices)) if radius_um is None else np.asarray(radius_um)
    if radii.shape != (len(vertices),) or not np.isfinite(radii).all() or np.any(radii < 0):
        raise ValueError('Boundary targets require one finite nonnegative radius per vertex')
    distance_um = (vertex_columns - boundary[vertex_rows]) * px
    near_boundary = distance_um <= radii + tolerance_um
    vertex_labels = labels[vertex_rows, vertex_columns]
    reached_labels = set(vertex_labels[near_boundary])

    targets = []
    for label in np.unique(band_labels):
        if label == 0 or label in reached_labels:
            continue
        candidates = band_labels == label
        contact_rows = candidates.any(axis=1)
        intervals = np.flatnonzero(np.diff(np.r_[False, contact_rows, False])).reshape(-1, 2)
        spans = arc[intervals[:, 1] - 1] - arc[intervals[:, 0]] + px
        widest = int(np.argmax(spans))
        if spans[widest] < min_contact_um:
            continue
        start, stop = intervals[widest]
        # Choose the contact midpoint along the curve, then its nearest mask pixel.
        row_ids = np.arange(start, stop)
        midpoint = (arc[start] + arc[stop - 1]) / 2
        row = int(row_ids[np.argmin(abs(arc[row_ids] - midpoint))])
        column = int(columns[row, np.flatnonzero(candidates[row])[0]])
        targets.append((row, column, 0))
    return targets


def _combine_graphs(graphs, px):
    """Convert physical coordinates to native Y/X pixels and offset edge indices."""
    vertices, edges, radii = [], [], []
    offset = 0
    for key in sorted(graphs):
        graph = graphs[key]
        points = np.rint(graph.vertices / px).astype('int64')
        if np.any(points[:, 2]) or not np.allclose(points * px, graph.vertices, atol=1e-3, rtol=0):
            raise ValueError('Unexpected coordinate mapping')
        vertices.append(points[:, :2])
        edges.append(graph.edges.astype('int64') + offset)
        radii.append(graph.radii)
        offset += len(points)
    return (np.concatenate(vertices) if vertices else np.empty((0, 2), dtype='int64'),
            np.concatenate(edges) if edges else np.empty((0, 2), dtype='int64'),
            np.concatenate(radii) if radii else np.empty(0))


def _edge_coordinates(vertices, edges):
    return {tuple(sorted((tuple(vertices[a]), tuple(vertices[b])))) for a, b in edges}


def remove_short_components(graph, px, minimum_um):
    """Keep whole components whose summed edge length is at least minimum_um.

    Connectivity comes from graph edges, not proximity or raster adjacency.
    Short branches attached to a retained tree stay. The input graph and vessel
    mask are not modified. Zero disables removal, including isolated vertices.
    """
    if not np.isfinite(minimum_um) or minimum_um < 0 or not np.isfinite(px) or px <= 0:
        raise ValueError('Component cutoff must be nonnegative and pixel size positive')
    vertices, edges = graph['vertices_yx_pixels'], graph['edges']
    adjacency = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
                          shape=(len(vertices), len(vertices))).tocsr()
    count, labels = connected_components(adjacency, directed=False)
    edge_pixels = np.linalg.norm(vertices[edges[:, 1]] - vertices[edges[:, 0]], axis=1)
    lengths_um = np.bincount(labels[edges[:, 0]], weights=edge_pixels * px, minlength=count)
    kept_components = lengths_um >= minimum_um
    keep_vertex = kept_components[labels]
    keep_edge = keep_vertex[edges[:, 0]]
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[keep_vertex] = np.arange(np.count_nonzero(keep_vertex))
    cleaned = dict(vertices_yx_pixels=vertices[keep_vertex],
                   edges=remap[edges[keep_edge]], radius_um=graph['radius_um'][keep_vertex])

    degree = np.bincount(cleaned['edges'].ravel(), minlength=len(cleaned['vertices_yx_pixels']))
    junctions, branches = branch_counts(degree)
    stats = dict(length_mm=float(edge_pixels[keep_edge].sum() * px / 1000),
                 endpoints=int(np.count_nonzero(degree == 1)),
                 junction_vertices=junctions, branches=branches,
                 components=int(kept_components.sum()))
    stats['cleanup'] = dict(min_component_length_um=minimum_um,
        input_components=int(count), retained_components=stats['components'],
        removed_components=int(np.count_nonzero(~kept_components)),
        removed_length_mm=float(edge_pixels[~keep_edge].sum() * px / 1000),
        component_lengths_um=lengths_um.tolist())
    return cleaned, stats


def branch_counts(degree):
    """Count nodes of degree >=3 and maximal paths in an acyclic graph.

    Degree-2 nodes only subdivide a branch. Count each path once from its two
    ends (endpoint or junction). Isolated degree-0 nodes contribute no branch.
    Adjacent junction nodes remain distinct; no arbitrary merge radius is used.
    """
    junction = degree >= 3
    path_ends = np.count_nonzero(degree == 1) + degree[junction].sum()
    return int(junction.sum()), int(path_ends // 2)
