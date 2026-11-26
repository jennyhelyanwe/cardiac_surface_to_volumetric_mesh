"""Endocardial activation times transferred from a reference heart (currently rodero_05,
as a physcardems case folder) onto another biventricular mesh. A stand-in until
personalised activation is available. Used by activation.py --method reference.

Both hearts get the same coordinate construction, so no UVC conventions are involved:
long axis from the LV apex (the LV endocardial point farthest from the mitral centre) to
the mitral centre, normalised height 0 at the apex and 1 at the mitral centre, and the
angle around that axis measured from the septal direction (LV towards RV cavity centre).
Each target endocardial point takes the LAT of the nearest reference endocardial point of
the same ventricle in (height, angle).

Environment: cardiac_mesh_dolfinx.
"""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from mpi4py import MPI
import dolfinx
import io4dolfinx
import cardiac_geometries.geometry

TDIM = 3
ANGLE_WEIGHT = 0.3     # 1 rad around the long axis counts as 0.3 of the apex-to-mitral length


def heart_frame(lv_pts, rv_pts, mitral_centre, angle_weight=ANGLE_WEIGHT):
    """Returns (embed, length): embed(x) -> (h, w cos a, w sin a) in the heart's own frame."""
    apex = lv_pts[np.argmax(np.linalg.norm(lv_pts - mitral_centre, axis=1))]
    axis = mitral_centre - apex
    length = np.linalg.norm(axis)
    axis = axis / length
    sep = rv_pts.mean(axis=0) - lv_pts.mean(axis=0)
    sep = sep - np.dot(sep, axis) * axis
    sep = sep / np.linalg.norm(sep)
    third = np.cross(axis, sep)

    def embed(x):
        d = x - apex
        h = d @ axis / length
        a = np.arctan2(d @ third, d @ sep)
        return np.column_stack([h, angle_weight * np.cos(a), angle_weight * np.sin(a)])
    return embed, length


def load_reference_endocardium(geometry_dir, lv_tag=30, rv_tag=20, lv_plug_tags=(7, 9)):
    """LV/RV endocardial points (m), their lat_ms, the mitral centre, and lat_ms at all nodes,
    from a physcardems case with valve plugs (the larger LV plug is taken as the mitral)."""
    geometry_dir = Path(geometry_dir)
    geo = cardiac_geometries.geometry.Geometry.from_folder(MPI.COMM_WORLD, geometry_dir)
    mesh = geo.mesh
    mesh.topology.create_connectivity(TDIM - 1, TDIM)
    W = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    lat = dolfinx.fem.Function(W)
    io4dolfinx.read_function(filename=geometry_dir / "ep_node_fields.bp", u=lat, name="lat_ms")
    d, dof_of_node = cKDTree(W.tabulate_dof_coordinates()).query(mesh.geometry.x)
    assert d.max() < 1e-12, "P1 dofs do not coincide with mesh nodes"
    lat_node = lat.x.array[dof_of_node]

    pts, times = {}, {}
    for k, tag in (("LV", lv_tag), ("RV", rv_tag)):
        nodes = np.unique(dolfinx.mesh.entities_to_geometry(mesh, TDIM - 1, geo.ffun.find(tag)))
        pts[k], times[k] = mesh.geometry.x[nodes], lat_node[nodes]

    plug = np.isin(geo.cfun.values, lv_plug_tags)
    cells, tags = geo.cfun.indices[plug], geo.cfun.values[plug]
    mitral_tag = max(lv_plug_tags, key=lambda t: np.sum(tags == t))
    mid = dolfinx.mesh.compute_midpoints(mesh, TDIM, cells[tags == mitral_tag].astype(np.int32))
    return pts, times, mid.mean(axis=0), lat_node


def map_endocardial_lat(reference_dir, lv_pts, rv_pts, mitral_centre, verbose=True):
    """LAT (ms) for the target's LV and RV endocardial points, from the reference case.
    Target points may be in any length unit: both frames are normalised."""
    r_pts, r_lat, r_mitral, r_all = load_reference_endocardium(reference_dir)
    embed_r, len_r = heart_frame(r_pts["LV"], r_pts["RV"], r_mitral)
    embed_t, len_t = heart_frame(lv_pts, rv_pts, mitral_centre)
    target = {"LV": lv_pts, "RV": rv_pts}
    out = {}
    for k in ("LV", "RV"):
        dist, nearest = cKDTree(embed_r(r_pts[k])).query(embed_t(target[k]))
        out[k] = r_lat[k][nearest]
        if verbose:
            print(f"  {k}: reference endo LAT {r_lat[k].min():.1f} to {r_lat[k].max():.1f} ms -> "
                  f"target {out[k].min():.1f} to {out[k].max():.1f} ms "
                  f"(match distance median {np.median(dist):.3f}, max {dist.max():.3f})")
    if verbose:
        print(f"  reference total activation {r_all.max() - r_all.min():.1f} ms; "
              f"apex-to-mitral length reference {len_r:.4g}, target {len_t:.4g} (own units)")
    return out["LV"], out["RV"]