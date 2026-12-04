"""Remove short disconnected trees from the final TEASAR graph."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def branch_counts(degree):
    """Count nodes of degree >=3 and maximal paths in an acyclic graph.

    Degree-2 nodes only subdivide a branch. Count each path once from its two
    ends (endpoint or junction). Isolated degree-0 nodes contribute no branch.
    Adjacent junction nodes remain distinct; no arbitrary merge radius is used.
    """
    junction = degree >= 3
    path_ends = np.count_nonzero(degree == 1) + degree[junction].sum()
    return int(junction.sum()), int(path_ends // 2)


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
