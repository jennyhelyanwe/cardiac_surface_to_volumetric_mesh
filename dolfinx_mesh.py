"""dolfinx helpers for the model-input stages: build the dolfinx mesh from the TetGen
mesh and map between dolfinx and input ordering. Environment: cardiac_mesh_dolfinx."""
import numpy as np
from mpi4py import MPI
from scipy.spatial import cKDTree
import basix.ufl
import dolfinx

MM_TO_M = 1e-3


def to_dolfinx(P_mm, T):
    """Serial dolfinx mesh in metres. Returns (mesh, orig, geom_in):
    orig[c] = input tet of dolfinx cell c, geom_in[i] = input node of dolfinx geometry node i."""
    assert MPI.COMM_WORLD.size == 1, "run this serially"
    element = basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,))
    mesh = dolfinx.mesh.create_mesh(MPI.COMM_WORLD, T, element, P_mm * MM_TO_M)
    tdim = mesh.topology.dim
    ncells = mesh.topology.index_map(tdim).size_local
    orig = np.asarray(mesh.topology.original_cell_index)[:ncells]
    d, geom_in = cKDTree(P_mm).query(mesh.geometry.x / MM_TO_M)
    assert d.max() < 1e-6, f"node match failed, max {d.max():.2e} mm"
    mesh.topology.create_connectivity(tdim - 1, tdim)
    return mesh, orig, geom_in


def facet_tags(mesh, geom_in, face_nodes, values):
    """Facet tags on the exterior facets from labelled boundary faces given by input node triples.
    Returns (meshtags, exterior facet indices, facet geometry nodes)."""
    tdim = mesh.topology.dim
    ext = np.sort(dolfinx.mesh.exterior_facet_indices(mesh.topology))
    fx = dolfinx.mesh.entities_to_geometry(mesh, tdim - 1, ext)
    lookup = {tuple(k): int(v) for k, v in zip(np.sort(face_nodes, axis=1), values)}
    keys = np.sort(geom_in[fx], axis=1)
    missing = sum(tuple(k) not in lookup for k in keys)
    assert missing == 0 and len(keys) == len(lookup), \
        f"boundary faces do not match the exterior facets ({missing} missing, {len(keys)} vs {len(lookup)})"
    vals = np.array([lookup[tuple(k)] for k in keys], dtype=np.int32)
    return dolfinx.mesh.meshtags(mesh, tdim - 1, ext.astype(np.int32), vals), ext, fx


def cell_vectors(u, ncells):
    """Per-cell vectors of a DG0 vector Function, in dolfinx cell order."""
    dofs = u.function_space.dofmap.list[:ncells, 0]
    return u.x.array.reshape(-1, 3)[dofs]