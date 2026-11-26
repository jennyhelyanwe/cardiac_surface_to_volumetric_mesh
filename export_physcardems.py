"""Stage: export a case as a physcardems case (format only: no modelling decisions here).

    python export_physcardems.py --dataset popht --case POP-HT_01-08 [--out <physcardems case folder>]

Environment: cardiac_mesh_dolfinx.
Reads: the TetGen mesh; model_inputs/ boundary_faces, tissue, f0, s0, n0, lat_ms, celltype;
the rule-based electrodes.
Writes, in --out (default config.PHYSCARDEMS/cases/<dataset name>/<case without prefix>):
    <case>_dolfinx/   mesh (m), facet tags (LV 30, RV 20, EPI 40, BASE 10 empty: valves are open),
                      cell tags (1 LV, 2 RV, 7-10 valve rings), DG0 fibres, ep_node_fields.bp
                      (lat_ms, celltype), plus volume_check.vtu and facets_check.vtp in mm
    <case>_electrode_xyz.csv (mm), case.toml
The steady-state cell folder is not written here: copy it from cases/rodero_05.
"""
import shutil
from pathlib import Path
import numpy as np
from mpi4py import MPI
from scipy.spatial import cKDTree
import dolfinx
import io4dolfinx
import pyvista as pv
import cardiac_geometries.geometry
import pulse

from pipeline_common import case_parser, CasePaths, read_input_mesh, FACE_TAGS, TISSUE_TAGS
from dolfinx_mesh import to_dolfinx, facet_tags, MM_TO_M

MARKERS = {"LV": [FACE_TAGS["LV"], 2], "RV": [FACE_TAGS["RV"], 2], "EPI": [FACE_TAGS["EPI"], 2], "BASE": [10, 2]}
CT_NAMES = {0: "endo", 1: "epi", 2: "mid"}


def main():
    ap = case_parser(__doc__.strip().splitlines()[0])
    ap.add_argument("--out", type=Path, default=None, help="physcardems case folder to write")
    args = ap.parse_args()
    paths = CasePaths.build(args.dataset, args.case)
    case_dir = (args.out or paths.physcardems_case).expanduser()
    outdir = case_dir / f"{paths.case}_dolfinx"
    print(f"{paths.case}: DS frame {paths.frame} -> {case_dir}")
    case_dir.mkdir(parents=True, exist_ok=True)
    if outdir.exists():
        shutil.rmtree(outdir)

    P, T = read_input_mesh(paths)
    faces = np.load(paths.model_input("boundary_faces"))
    tissue = np.load(paths.model_input("tissue"))
    fib = {k: np.load(paths.model_input(k)) for k in ("f0", "s0", "n0")}
    lat = np.load(paths.model_input("lat_ms"))
    celltype = np.load(paths.model_input("celltype"))
    method_file = paths.model_inputs / f"{paths.case}_frame{paths.frame:03d}_activation_method.txt"
    activation = method_file.read_text().strip() if method_file.exists() else "unknown"

    # mesh, tags, fibres
    mesh, orig, geom_in = to_dolfinx(P, T)
    tdim = mesh.topology.dim
    ncells = len(orig)
    ffun, ext, fx = facet_tags(mesh, geom_in, faces[:, :3], faces[:, 3])
    ffun.name = "Facet tags"
    cfun = dolfinx.mesh.meshtags(mesh, tdim, np.arange(ncells, dtype=np.int32), tissue[orig].astype(np.int32))
    cfun.name = "Cell tags"
    V = dolfinx.fem.functionspace(mesh, ("DG", 0, (3,)))
    cell_dofs = V.dofmap.list[:ncells, 0]
    funcs = {}
    for name, v in fib.items():
        u = dolfinx.fem.Function(V, name=name)
        u.x.array.reshape(-1, 3)[cell_dofs] = v[orig]
        funcs[name] = u

    # EP node fields
    W = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    tree_P = cKDTree(P)
    dof_in = tree_P.query(W.tabulate_dof_coordinates() / MM_TO_M)[1]
    node_vals = {"lat_ms": lat, "celltype": celltype}
    node_funcs = {}
    for name, vals in node_vals.items():
        u = dolfinx.fem.Function(W, name=name)
        u.x.array[:] = vals[dof_in]
        node_funcs[name] = u

    # checks
    geo = cardiac_geometries.geometry.Geometry(
        mesh=mesh, markers=MARKERS, ffun=ffun, cfun=cfun, f0=funcs["f0"], s0=funcs["s0"], n0=funcs["n0"],
        info={"source": f"{paths.case} DS frame {paths.frame}, biv-me + TetGen + cardiac_surface_to_volumetric_mesh",
              "units": "m", "fibre_space": "DG_0", "fibres": "fenicsx-ldrb (fibres_ldrb.py)",
              "activation": activation,
              "cell_tags": "1 LV myo, 2 RV myo, 7-10 valve rings (mitral, tricuspid, aortic, pulmonary)",
              "ep_node_fields": "ep_node_fields.bp: lat_ms, celltype (ToR-ORd 0 endo 1 epi 2 mid)"},
    )
    hg = pulse.HeartGeometry.from_cardiac_geometries(geo, metadata={"quadrature_degree": 4})
    print("surfaces:")
    for k, (mid, _) in MARKERS.items():
        area = dolfinx.fem.assemble_scalar(dolfinx.fem.form(1.0 * hg.ds(mid))) * 1e4
        print(f"  {k:4s} id={mid} facets={int(np.sum(ffun.values == mid))} area={area:.1f} cm^2")
    for k in ("LV", "RV"):
        v_lid = dolfinx.fem.assemble_scalar(dolfinx.fem.form(hg.volume_form(marker=k) * hg.ds(MARKERS[k][0]))) * 1e6
        print(f"  {k} cavity volume (flat lid, as physcardems measures it): {v_lid:.1f} mL")
    print("tissue types:")
    for name, t in TISSUE_TAGS.items():
        print(f"  {t:2d} {name}: {int(np.sum(tissue == t))} cells")
    print(f"LAT {lat.min():.1f} to {lat.max():.1f} ms; activation: {activation}")

    # save
    geo.save_folder(outdir)
    for name, u in node_funcs.items():
        io4dolfinx.write_function(filename=outdir / "ep_node_fields.bp", u=u, name=name)
    grid = pv.UnstructuredGrid({pv.CellType.TETRA: T}, P)
    grid.cell_data["tissue"] = tissue
    grid.cell_data["f0"] = fib["f0"]
    grid.cell_data["s0"] = fib["s0"]
    grid.point_data["lat_ms"] = lat
    grid.point_data["celltype"] = celltype
    grid.save(outdir / "volume_check.vtu")
    fgrid = pv.PolyData(P[faces[:, :3]].reshape(-1, 3),
                        np.hstack([np.full((len(faces), 1), 3), np.arange(3 * len(faces)).reshape(-1, 3)]))
    fgrid.cell_data["tag"] = faces[:, 3]
    fgrid.save(outdir / "facets_check.vtp")

    el_mm = np.asarray(np.load(paths.electrodes, allow_pickle=True), dtype=float).reshape(10, 3) / 1000.0
    np.savetxt(case_dir / f"{paths.case}_electrode_xyz.csv", el_mm, delimiter=",")

    # round trip
    geo2 = cardiac_geometries.geometry.Geometry.from_folder(MPI.COMM_WORLD, outdir)
    ok = geo2.markers == MARKERS and geo2.cfun is not None
    for k, (mid, _) in MARKERS.items():
        ok &= int(np.sum(ffun.values == mid)) == int(np.sum(geo2.ffun.values == mid))
    W2 = dolfinx.fem.functionspace(geo2.mesh, ("Lagrange", 1))
    dof_in2 = tree_P.query(W2.tabulate_dof_coordinates() / MM_TO_M)[1]
    for name, vals in node_vals.items():
        u2 = dolfinx.fem.Function(W2, name=name)
        io4dolfinx.read_function(filename=outdir / "ep_node_fields.bp", u=u2, name=name)
        diff = np.abs(u2.x.array - vals[dof_in2]).max()
        ok &= diff < 1e-12
        print(f"  round-trip {name} max abs difference {diff:.2e}")
    print("ROUND TRIP OK" if ok else "ROUND TRIP FAILED")

    (case_dir / "case.toml").write_text(f'''# {paths.case}: biv-me fit at diastasis (frame {paths.frame}), open valves with stiff valve rings
# written by cardiac_surface_to_volumetric_mesh/export_physcardems.py; activation: {activation}
name = "{paths.case}"

[geometry]
dir = "{outdir.name}"
myocardium_cell_tags = [1, 2]
rv_myocardium_cell_tags = [2]          # 1 LV myo, 2 RV myo, 7-10 valve rings

[geometry.tags]
LV = 30
RV = 20
EPI = 40
BASE = 10                              # empty: valves are open

[ecg]
electrodes = "{paths.case}_electrode_xyz.csv"
unit_scale = 1e-3                      # electrode file in mm, mesh in m
''')
    print(f"wrote {outdir}, {case_dir / 'case.toml'}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()