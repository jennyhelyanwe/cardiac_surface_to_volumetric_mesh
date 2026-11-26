"""Stage: activation map and cell types.

    python activation.py --dataset popht --case POP-HT_01-08 [--method reference|uniform]

Environment: cardiac_mesh_dolfinx (the reference method reads a physcardems case).
Reads: the TetGen mesh; model_inputs/ boundary_faces, valve_rims, f0; boundary_tags/ tm_ep.
Writes (model_inputs/), per node, input ordering:
    lat_ms.npy     activation time (ms)
    celltype.npy   ToR-ORd 0 endo, 1 epi, 2 mid, from t = 1 - tm_ep (0 endo, 1 epi)
Methods (endocardial start times, then the same anisotropic graph eikonal through the wall):
    reference  endocardial LAT mapped from a reference case (default config.REFERENCE_ACTIVATION,
               rodero_05) by long-axis height and angle; see reference_activation.py
    uniform    placeholder: endocardium more than SEED_MIN_RIM_MM from a valve rim at LAT_OFFSET_MS
Personalised activation can be added later as another method.
"""
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from config import REFERENCE_ACTIVATION
from pipeline_common import case_parser, CasePaths, read_input_mesh, load_rims, FACE_TAGS

MM_TO_M = 1e-3
CV_FIBRE, CV_CROSS = 0.6, 0.3          # m/s
ENDO_FRACTION, MID_FRACTION = 0.3, 0.3  # of t = 1 - tm_ep
SEED_MIN_RIM_MM = 10.0                  # uniform method
LAT_OFFSET_MS = 130.0                   # uniform method: as rodero_05, just after end-diastole (120 ms)
CT_NAMES = {0: "endo", 1: "epi", 2: "mid"}


def graph_eikonal(x_m, tets, cell_f, seeds, t0):
    """Anisotropic graph eikonal (ms) from seed nodes with start times t0, over first-neighbour edges.
    Edge time sqrt(d^T D^-1 d) with D = cv_t^2 I + (cv_f^2 - cv_t^2) f f^T, f from the cell
    the edge belongs to; an edge shared by several cells keeps its fastest time.
    A super-source linked to each seed with weight t0 gives each seed its own start time."""
    n = len(x_m)
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    e = np.sort(np.vstack([tets[:, [i, j]] for i, j in pairs]), axis=1)
    c = np.tile(np.arange(len(tets)), len(pairs))
    d = x_m[e[:, 1]] - x_m[e[:, 0]]
    L2 = np.sum(d * d, axis=1)
    df = np.sum(d * cell_f[c], axis=1)
    t = np.sqrt(np.maximum((L2 - df**2) / CV_CROSS**2 + df**2 / CV_FIBRE**2, 0.0)) * 1e3
    key = e[:, 0] * n + e[:, 1]
    order = np.lexsort((t, key))
    key, e, t = key[order], e[order], t[order]
    first = np.r_[True, key[1:] != key[:-1]]
    e, t = e[first], t[first]
    rows = np.r_[e[:, 0], e[:, 1], np.full(len(seeds), n)]
    cols = np.r_[e[:, 1], e[:, 0], seeds]
    vals = np.r_[t, t, t0 + 1e-9]
    G = sp.coo_matrix((vals, (rows, cols)), shape=(n + 1, n + 1)).tocsr()
    lat = dijkstra(G, indices=n, directed=True)[:n]
    assert np.all(np.isfinite(lat)), "some nodes were not reached by the activation"
    return lat


def main():
    ap = case_parser(__doc__.strip().splitlines()[0])
    ap.add_argument("--method", choices=("reference", "uniform"), default="reference")
    ap.add_argument("--reference", type=Path, default=REFERENCE_ACTIVATION,
                    help="reference physcardems geometry folder (reference method)")
    args = ap.parse_args()
    paths = CasePaths.build(args.dataset, args.case)
    print(f"{paths.case}: DS frame {paths.frame}")

    P, T = read_input_mesh(paths)
    faces = np.load(paths.model_input("boundary_faces"))
    rims = load_rims(paths)
    f0 = np.load(paths.model_input("f0"))
    tm = np.load(paths.tag("tm_ep"))

    t = 1.0 - tm
    celltype = np.full(len(P), 1.0)
    celltype[t < ENDO_FRACTION + MID_FRACTION] = 2.0
    celltype[t < ENDO_FRACTION] = 0.0

    endo = {k: np.unique(faces[faces[:, 3] == FACE_TAGS[k], :3]) for k in ("LV", "RV")}
    for k, idx in endo.items():
        print(f"  celltype on {k} endocardial nodes:",
              {CT_NAMES[int(c)]: int(n) for c, n in zip(*np.unique(celltype[idx], return_counts=True))})

    if args.method == "reference":
        from reference_activation import map_endocardial_lat
        print(f"activation: endocardial LAT from {args.reference}")
        t_lv, t_rv = map_endocardial_lat(args.reference, P[endo["LV"]], P[endo["RV"]], rims["mitral"].mean(axis=0))
        seeds, t0 = np.r_[endo["LV"], endo["RV"]], np.r_[t_lv, t_rv]
        seeds, first = np.unique(seeds, return_index=True)   # nodes on both LV and RV keep one time
        t0 = t0[first]
    else:
        seeds = np.unique(np.r_[endo["LV"], endo["RV"]])
        seeds = seeds[cKDTree(np.vstack(list(rims.values()))).query(P[seeds])[0] > SEED_MIN_RIM_MM]
        t0 = np.full(len(seeds), LAT_OFFSET_MS)
        print(f"activation: uniform, endocardium more than {SEED_MIN_RIM_MM:.0f} mm from a rim at {LAT_OFFSET_MS:.0f} ms")

    lat = graph_eikonal(P * MM_TO_M, T, f0, seeds, t0)
    print(f"LAT: {len(seeds)} endocardial seeds, {lat.min():.1f} to {lat.max():.1f} ms "
          f"(total activation {lat.max() - lat.min():.1f} ms)")

    np.save(paths.model_input("lat_ms"), lat)
    np.save(paths.model_input("celltype"), celltype)
    (paths.model_inputs / f"{paths.case}_frame{paths.frame:03d}_activation_method.txt").write_text(
        f"{args.method}" + (f" {args.reference}" if args.method == "reference" else "") + "\n")
    print(f"wrote lat_ms, celltype to {paths.model_inputs}")


if __name__ == "__main__":
    main()