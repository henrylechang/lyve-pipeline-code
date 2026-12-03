"""Approved native-resolution 2D Kimimaro 5.9.0 TEASAR adapter.

Default parameters from the reviewed experiment: scale=3, const=10 micrometers.
Graph edges, not incidental raster adjacency, define tree centerline length.
Optional boundary targets are traced after the ordinary TEASAR tree.
"""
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


def branch_counts(degree):
    """Count nodes of degree >=3 and maximal paths in an acyclic graph.

    Degree-2 nodes only subdivide a branch. Count each path once from its two
    ends (endpoint or junction). Isolated degree-0 nodes contribute no branch.
    Adjacent junction nodes remain distinct; no arbitrary merge radius is used.
    """
    junction = degree >= 3
    path_ends = np.count_nonzero(degree == 1) + degree[junction].sum()
    return int(junction.sum()), int(path_ends // 2)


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


def extract(mask, px, profile, *, boundary=None, contact_tolerance_um=2., min_contact_um=5.):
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
    raster = np.zeros_like(mask)
    if len(vertices):
        if not mask[vertices[:, 0], vertices[:, 1]].all():
            raise ValueError('Centerline left approved vessel mask')
        raster[vertices[:, 0], vertices[:, 1]] = True
    delta = vertices[edges[:, 1]] - vertices[edges[:, 0]]
    if len(delta) and np.max(np.abs(delta)) > 1:
        raise ValueError('Unexpected non-adjacent graph edge')
    degree = np.bincount(edges.ravel(), minlength=len(vertices))
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
                       shape=(len(vertices), len(vertices))).tocsr()
    count = connected_components(graph, directed=False, return_labels=False) if len(vertices) else 0
    mask_count = ndi.label(mask, np.ones((3, 3)))[1]
    if count != mask_count:
        raise ValueError(f'Component loss/split: {mask_count} input, {count} output')
    cycles = len(edges) - len(vertices) + count
    if cycles:
        raise ValueError('Unexpected cycle in TEASAR tree')
    junctions, branches = branch_counts(degree)
    stats = dict(length_mm=float(np.linalg.norm(delta, axis=1).sum()*px/1000),
                 endpoints=int(np.count_nonzero(degree == 1)),
                 junction_vertices=junctions, branches=branches,
                 components=int(count), cycles=int(cycles))
    if boundary is not None:
        stats['boundary_contact_targets'] = len(targets)
        stats['baseline_edges_preserved'] = True
    return raster, dict(vertices_yx_pixels=vertices, edges=edges, radius_um=radii), stats

