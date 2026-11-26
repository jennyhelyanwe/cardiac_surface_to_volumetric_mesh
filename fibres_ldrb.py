"""Stage: fibres with fenicsx-ldrb (replaces fibre.py, whose nodal fibres were scrambled
by dof ordering).

    python fibres_ldrb.py --dataset popht --case POP-HT_01-08

Environment: cardiac_mesh_dolfinx.
Reads: the TetGen mesh; model_inputs/ boundary_faces, valve_rims; boundary_tags/ tm_ep (check only).
Writes (model_inputs/): f0.npy, s0.npy, n0.npy, per tet (DG0), input ordering.
ldrb's base is the collar of boundary faces within one median edge length of a valve rim;
LV, RV and EPI come from boundary_faces.
"""
import numpy as np
from scipy.spatial import cKDTree
import ldrb

from pipeline_common import case_parser, CasePaths, read_input_mesh, median_edge_length, load_rims, FACE_TAGS
from dolfinx_mesh import to_dolfinx, facet_tags, cell_vectors

BASE_WIDTH = 1.0        # ldrb base: boundary faces within this many median edge lengths of a rim
BASE_TAG = 11
ANGLES = dict(alpha_endo_lv=40, alpha_epi_lv=-50, alpha_endo_rv=80, alpha_epi_rv=-25,
              alpha_endo_sept=80, alpha_epi_sept=-25, beta_endo_lv=-65, beta_epi_lv=25,
              beta_endo_rv=0, beta_epi_rv=0, beta_endo_sept=0, beta_epi_sept=0)


def main():
    args = case_parser(__doc__.strip().splitlines()[0]).parse_args()
    paths = CasePaths.build(args.dataset, args.case)
    print(f"{paths.case}: DS frame {paths.frame}")

    P, T = read_input_mesh(paths)
    faces = np.load(paths.model_input("boundary_faces"))
    rims = load_rims(paths)
    h = median_edge_length(P, T)

    rim_dist = cKDTree(np.vstack(list(rims.values()))).query(P[faces[:, :3]].mean(axis=1))[0]
    labels = np.where(rim_dist < BASE_WIDTH * h, BASE_TAG, faces[:, 3])
    print(f"ldrb base: {int(np.sum(labels == BASE_TAG))} of {len(faces)} boundary faces "
          f"within {BASE_WIDTH * h:.1f} mm of a valve rim")

    mesh, orig, geom_in = to_dolfinx(P, T)
    ffun, _, _ = facet_tags(mesh, geom_in, faces[:, :3], labels)
    fs = ldrb.dolfinx_ldrb(mesh=mesh, fiber_space="DG_0", ffun=ffun,
                           markers={"lv": [FACE_TAGS["LV"]], "rv": [FACE_TAGS["RV"]],
                                    "epi": [FACE_TAGS["EPI"]], "base": [BASE_TAG]},
                           **ANGLES)
    ncells = len(orig)
    out = {}
    for name in ("f0", "s0", "n0"):
        v = np.empty((len(T), 3))
        v[orig] = cell_vectors(getattr(fs, name), ncells)
        out[name] = v
        nrm = np.linalg.norm(v, axis=1)
        print(f"  |{name}| min={nrm.min():.6f} max={nrm.max():.6f}")
    print(f"  max|f0.s0|={np.abs(np.sum(out['f0'] * out['s0'], axis=1)).max():.2e} "
          f"max|f0.n0|={np.abs(np.sum(out['f0'] * out['n0'], axis=1)).max():.2e}")

    # check: fibres should lie across the transmural direction (grad tm_ep)
    tm = np.load(paths.tag("tm_ep"))
    J = P[T[:, 1:]] - P[T[:, [0]]]
    g = np.linalg.solve(J, (tm[T[:, 1:]] - tm[T[:, [0]]])[..., None])[..., 0]
    gn = np.linalg.norm(g, axis=1)
    use = gn > 1e-3 * np.median(gn)
    ghat = g[use] / gn[use, None]
    cf = np.abs(np.sum(out["f0"][use] * ghat, axis=1))
    print(f"fibre check (|f0 . transmural|, ~0 expected, ~0.5 if scrambled): "
          f"median {np.median(cf):.3f}, 90% {np.percentile(cf, 90):.3f}")
    if np.median(cf) > 0.2:
        raise SystemExit("fibres look wrong: not saved")

    for name, v in out.items():
        np.save(paths.model_input(name), v)
    print(f"wrote f0, s0, n0 to {paths.model_inputs}")


if __name__ == "__main__":
    main()