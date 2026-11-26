"""Stage: surface regions (replaces find_valve_rings.py).

    python surface_regions.py --dataset popht --case POP-HT_01-08

Environment: either (pyvista and scipy only).
Reads (boundary_tags/): ab, rvlv; the TetGen mesh; the biv-me surfaces.
Writes (model_inputs/):
    boundary_faces.npy  (n_faces, 4): three input node indices and a label (LV 30, RV 20, EPI 40),
                        from the nearest biv-me surface to each boundary face of the tet mesh
    valve_rims.npz      mitral, aortic, tricuspid, pulmonary: rim points (mm), densified to 0.5 mm
    tissue.npy          per tet: 1 LV myo, 2 RV myo (split at rvlv = 0.5), 7-10 valve rings
                        (cells within one median edge length of a rim)
Rims: LV loops are mitral (larger) and aortic; the RV surface has three loops, and the one
with the lowest mean ab is biv-me's septal seam, the other two are tricuspid (larger) and pulmonary.
"""
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

from pipeline_common import (case_parser, CasePaths, read_input_mesh, median_edge_length,
                             FACE_TAGS, TISSUE_TAGS)

RV_THRESHOLD = 0.5      # cells with mean rvlv above this are RV myocardium (0.5 = mid-septum)
RIM_STEP_MM = 0.5       # rim densification


def boundary_faces(T):
    faces = np.vstack([T[:, [0, 1, 2]], T[:, [0, 1, 3]], T[:, [0, 2, 3]], T[:, [1, 2, 3]]])
    _, idx, counts = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    return faces[idx[counts == 1]]


def boundary_loops(surface, ab, tree_P):
    """Open boundary loops of a surface: point count, densified points, mean ab."""
    edges = surface.extract_feature_edges(boundary_edges=True, non_manifold_edges=False,
                                          feature_edges=False, manifold_edges=False)
    loops = []
    for body in edges.split_bodies():
        pts = np.asarray(body.points)
        lines = body.cells_dict[pv.CellType.LINE]
        L = np.linalg.norm(pts[lines[:, 1]] - pts[lines[:, 0]], axis=1)
        k = max(2, int(np.ceil(L.max() / RIM_STEP_MM)) + 1)
        w = np.linspace(0.0, 1.0, k)[None, :, None]
        dense = (pts[lines[:, 0], None] * (1 - w) + pts[lines[:, 1], None] * w).reshape(-1, 3)
        loops.append({"n": len(pts), "pts": dense, "ab": float(ab[tree_P.query(pts)[1]].mean())})
    return loops


def main():
    args = case_parser(__doc__.strip().splitlines()[0]).parse_args()
    paths = CasePaths.build(args.dataset, args.case)
    paths.model_inputs.mkdir(parents=True, exist_ok=True)
    print(f"{paths.case}: DS frame {paths.frame}")

    P, T = read_input_mesh(paths)
    ab, rvlv = np.load(paths.tag("ab")), np.load(paths.tag("rvlv"))
    tree_P = cKDTree(P)
    surf = {"EPI": pv.read(paths.surface("EPICARDIAL")).triangulate(),
            "LV": pv.read(paths.surface("LV_ENDOCARDIAL")).triangulate(),
            "RV": pv.read(paths.surface("RV_ENDOCARDIAL")).triangulate()}

    # boundary faces -> nearest biv-me surface
    faces = boundary_faces(T)
    fc = P[faces].mean(axis=1)
    names = list(surf)
    D = np.column_stack([np.linalg.norm(fc - surf[k].find_closest_cell(fc, return_closest_point=True)[1], axis=1)
                         for k in names])
    labels = np.array([FACE_TAGS[k] for k in names])[D.argmin(axis=1)]
    Ds = np.sort(D, axis=1)
    print(f"boundary faces: {len(faces)}; distance to own surface max {Ds[:, 0].max():.2e} mm; "
          f"{int(np.sum(Ds[:, 1] < 0.5))} with a second surface within 0.5 mm (expect only valve rims)")
    for k in names:
        print(f"  {k:3s}: {int(np.sum(labels == FACE_TAGS[k]))} faces")

    # valve rims
    lv_loops = sorted(boundary_loops(surf["LV"], ab, tree_P), key=lambda l: l["n"], reverse=True)
    rv_loops = sorted(boundary_loops(surf["RV"], ab, tree_P), key=lambda l: l["ab"], reverse=True)
    print(f"LV loops (points, mean ab): {[(l['n'], round(l['ab'], 2)) for l in lv_loops]}")
    print(f"RV loops (points, mean ab): {[(l['n'], round(l['ab'], 2)) for l in rv_loops]}; lowest ab = septal seam")
    assert len(lv_loops) == 2, f"expected 2 LV loops (mitral, aortic), found {len(lv_loops)}"
    assert len(rv_loops) == 3, f"expected 3 RV loops (tricuspid, pulmonary, septal seam), found {len(rv_loops)}"
    rv_valves = sorted(rv_loops[:2], key=lambda l: l["n"], reverse=True)
    rims = {"mitral": lv_loops[0]["pts"], "aortic": lv_loops[1]["pts"],
            "tricuspid": rv_valves[0]["pts"], "pulmonary": rv_valves[1]["pts"]}

    # tissue: LV/RV myocardium, then valve rings
    tissue = np.where(rvlv[T].mean(axis=1) > RV_THRESHOLD, TISSUE_TAGS["RV myo"], TISSUE_TAGS["LV myo"])
    h = median_edge_length(P, T)
    cent = P[T].mean(axis=1)
    dist = np.column_stack([cKDTree(r).query(cent)[0] for r in rims.values()])
    in_ring = dist.min(axis=1) < h
    ring_tag = np.array([TISSUE_TAGS[f"{v} ring"] for v in rims])[dist.argmin(axis=1)]
    tissue = np.where(in_ring, ring_tag, tissue).astype(np.int32)
    print(f"ring width = median edge length = {h:.2f} mm")
    for name, t in TISSUE_TAGS.items():
        print(f"  {t:2d} {name}: {int(np.sum(tissue == t))} cells")

    np.save(paths.model_input("boundary_faces"), np.column_stack([faces, labels]).astype(np.int64))
    np.savez(paths.model_input("valve_rims", "npz"), **rims)
    np.save(paths.model_input("tissue"), tissue)
    print(f"wrote boundary_faces, valve_rims, tissue to {paths.model_inputs}")


if __name__ == "__main__":
    main()