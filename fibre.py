"""
Rule-based fibre orientation using ldrb (Bayer et al. 2012).
Requires: pip install ldrb (with legacy FEniCS installed separately)

Produces fibre, sheet, and sheet-normal vector fields on the volumetric mesh,
saved as .npy arrays matching the Cardiac-Digital-Twin-Pregnancy CSV format.
"""

import os
import numpy as np
import dolfin
import ldrb # 2022.1.0
import pyvista as pv
from scipy.spatial import cKDTree


def classify_facets_by_exact_match(mesh_fenics, surfaces, tol=1e-4):
    """Classify exterior facets by which original surface their vertices
    exactly match, instead of which surface is nearest in 3D.

    TetGen preserves boundary node coordinates exactly (it only adds new
    interior nodes -- see boundary_tagging.py), so every exterior vertex has
    an exact-coordinate match in exactly one of the original biv-me surfaces.
    Nearest-surface-in-3D classification (find_closest_cell) is unsafe here:
    in thin-walled regions (septum, outflow tracts) a facet on the RV
    epicardium can be geometrically closer to the LV endocardial surface
    (straight through the wall) than to its own epicardial surface, and
    gets silently mislabeled. Exact matching has no such failure mode.

    surfaces: dict of name -> (pyvista_surface, marker_int)
    Returns MeshFunction and count dict.
    """
    coords = mesh_fenics.coordinates()
    trees = {name: cKDTree(surf.points) for name, (surf, _) in surfaces.items()}

    vertex_label = np.full(len(coords), -1, dtype=int)
    vertex_name = [None] * len(coords)
    for name, (surf, marker) in surfaces.items():
        dist, _ = trees[name].query(coords, k=1)
        for v in np.where(dist < tol)[0]:
            if vertex_label[v] != -1 and vertex_label[v] != marker:
                print(f"WARNING: vertex {v} exactly matches both "
                      f"{vertex_name[v]!r} and {name!r} surfaces")
            vertex_label[v] = marker
            vertex_name[v] = name

    tdim = mesh_fenics.topology().dim()
    mf = dolfin.MeshFunction("size_t", mesh_fenics, tdim - 1, 0)
    counts = {name: 0 for name in surfaces}
    n_unmatched, n_mixed = 0, 0

    for facet in dolfin.facets(mesh_fenics):
        if not facet.exterior():
            continue
        verts = facet.entities(0)
        labels = [vertex_label[v] for v in verts]
        names = [vertex_name[v] for v in verts]

        if -1 in labels:
            matched = [(l, n) for l, n in zip(labels, names) if l != -1]
            n_unmatched += 1
            if not matched:
                continue
            label, name = matched[0]
        elif len(set(labels)) == 1:
            label, name = labels[0], names[0]
        else:
            vals, freq = np.unique(labels, return_counts=True)
            label = vals[np.argmax(freq)]
            name = names[labels.index(label)]
            n_mixed += 1

        mf[facet] = label
        counts[name] += 1

    if n_unmatched or n_mixed:
        print(f"[classify_facets_by_exact_match] {n_unmatched} facets had an "
              f"unmatched vertex, {n_mixed} had mixed labels (edge facets "
              f"resolved by majority vote)")
    print("Facet classification: " +
          ", ".join(f"{k}={v}" for k, v in counts.items()))
    return mf, counts


def build_fibre_boundary_markers(mesh_fenics, epi_surface, lvendo_surface,
                                   rvendo_freewall_surface, septal_patch_surface,
                                   ab_field, ab_base_threshold=0.99):
    # use marker 10 for base to avoid collision with interior facets (default 0)
    BASE_MARKER = 10
    surfaces = {
        "epi":    (epi_surface,              1),
        "lvendo": (lvendo_surface,           2),
        "rvendo": (rvendo_freewall_surface,  3),
        "septal": (septal_patch_surface,     3),
    }

    # classify by exact vertex match against each original surface -- NOT
    # by nearest-surface-in-3D, which misclassifies thin-walled regions
    ffun, _ = classify_facets_by_exact_match(mesh_fenics, surfaces)
    label_to_name = {1: "epi", 2: "lvendo", 3: "rvendo/septal"}

    # overlay the base marker wherever ab is high, overriding whatever
    # surface label the facet got above (base takes priority, matching
    # the original ordering)
    for facet in dolfin.facets(mesh_fenics):
        if not facet.exterior():
            continue
        verts = facet.entities(0)
        mean_ab = ab_field[verts].mean()
        if mean_ab > ab_base_threshold:
            ffun[facet] = BASE_MARKER

    # tally final counts straight from ffun so base overrides aren't
    # double-counted against their original surface label
    counts = {"base": 0, "epi": 0, "lvendo": 0, "rvendo_or_septal": 0}
    for facet in dolfin.facets(mesh_fenics):
        if not facet.exterior():
            continue
        val = ffun[facet]
        if val == BASE_MARKER:
            counts["base"] += 1
        elif val == 1:
            counts["epi"] += 1
        elif val == 2:
            counts["lvendo"] += 1
        elif val == 3:
            counts["rvendo_or_septal"] += 1

    print(f"Fibre boundary markers (final): base={counts['base']} (->10), "
          f"epi={counts['epi']} (->1), lvendo={counts['lvendo']} (->2), "
          f"rvendo+septal={counts['rvendo_or_septal']} (->3)")
    return ffun, BASE_MARKER

def compute_fibres(mesh_fenics, ffun, markers,
                   alpha_endo_lv=40,   alpha_epi_lv=-50,
                   alpha_endo_rv=80,   alpha_epi_rv=-25,
                   alpha_endo_sept=80, alpha_epi_sept=-25,
                   beta_endo_lv=-65,   beta_epi_lv=25,
                   beta_endo_rv=0,     beta_epi_rv=0,
                   beta_endo_sept=0,   beta_epi_sept=0):
    """Run ldrb rule-based fibre algorithm.
    Returns fibre, sheet, sheet_normal as (n_nodes, 3) numpy arrays."""

    angles = dict(
        alpha_endo_lv=alpha_endo_lv,
        alpha_epi_lv=alpha_epi_lv,
        alpha_endo_rv=alpha_endo_rv,
        alpha_epi_rv=alpha_epi_rv,
        alpha_endo_sept=alpha_endo_sept,
        alpha_epi_sept=alpha_epi_sept,
        beta_endo_lv=beta_endo_lv,
        beta_epi_lv=beta_epi_lv,
        beta_endo_rv=beta_endo_rv,
        beta_epi_rv=beta_epi_rv,
        beta_endo_sept=beta_endo_sept,
        beta_epi_sept=beta_epi_sept,
    )

    # fibre_fn, sheet_fn, sheet_normal_fn = ldrb.dolfin_ldrb(
    #     mesh=mesh_fenics,
    #     fiber_space="CG_1",
    #     ffun=ffun,
    #     markers=markers,
    #     **angles
    # )

    result = ldrb.dolfin_ldrb(
        mesh=mesh_fenics,
        fiber_space="CG_1",
        ffun=ffun,
        markers=markers,
        **angles
    )
    def fn_to_array(fn, mesh_fenics):
        """Extract (n_vertices, 3) array from dolfin CG1 vector Function.
        ldrb uses interleaved ordering: [x0,y0,z0, x1,y1,z1, ...]"""
        n = mesh_fenics.num_vertices()
        arr = fn.vector()[:]
        return arr.reshape(n, 3)

    f = fn_to_array(result.f0, mesh_fenics)
    s = fn_to_array(result.s0, mesh_fenics)
    n_arr = fn_to_array(result.n0, mesh_fenics)

    # normalise (should already be unit vectors but enforce it)
    f = f / np.linalg.norm(f, axis=1, keepdims=True)
    s = s / np.linalg.norm(s, axis=1, keepdims=True)
    n_arr = n_arr / np.linalg.norm(n_arr, axis=1, keepdims=True)

    print(f"Fibres computed: {f.shape[0]} nodes")
    print(f"Fibre norm check: mean={np.linalg.norm(f, axis=1).mean():.4f} "
          f"(should be 1.0)")
    f, s, n_arr = gram_schmidt_orthonormalise(f, s, n_arr)
    return f, s, n_arr

def gram_schmidt_orthonormalise(fibre, sheet, sheet_normal):
    """Ensure fibre, sheet, sheet_normal are orthonormal at every node
    via Gram-Schmidt. Fibre direction is kept as primary, sheet is
    orthogonalised against fibre, sheet_normal is recomputed as cross product."""
    f = fibre.copy()
    s = sheet.copy()

    # normalise fibre
    f_norm = np.linalg.norm(f, axis=1, keepdims=True)
    f = f / np.maximum(f_norm, 1e-12)

    # orthogonalise sheet against fibre, then normalise
    s = s - np.sum(s * f, axis=1, keepdims=True) * f
    s_norm = np.linalg.norm(s, axis=1, keepdims=True)
    s = s / np.maximum(s_norm, 1e-12)

    # sheet_normal = fibre x sheet (recomputed, guaranteed orthogonal)
    n = np.cross(f, s)

    print(f"Gram-Schmidt: mean fibre norm={np.linalg.norm(f, axis=1).mean():.6f}, "
          f"mean sheet norm={np.linalg.norm(s, axis=1).mean():.6f}, "
          f"mean normal norm={np.linalg.norm(n, axis=1).mean():.6f}")
    print(f"Orthogonality check: mean |f·s|={np.abs((f*s).sum(axis=1)).mean():.2e}, "
          f"mean |f·n|={np.abs((f*n).sum(axis=1)).mean():.2e}")
    return f, s, n

def visualise_fibre_boundary_markers(mesh_fenics, ffun, points, tets):
    grid = pv.UnstructuredGrid({pv.CellType.TETRA: tets}, points)
    tdim = mesh_fenics.topology().dim()
    mesh_fenics.init(tdim - 1, 0)

    node_marker = np.zeros(len(points), dtype=float)
    node_count  = np.zeros(len(points), dtype=int)

    for facet in dolfin.facets(mesh_fenics):
        if not facet.exterior():
            continue
        marker = ffun[facet]
        for v in facet.entities(0):
            node_marker[v] += marker
            node_count[v]  += 1

    mask = node_count > 0
    node_marker_avg = np.zeros(len(points))
    node_marker_avg[mask] = node_marker[mask] / node_count[mask]
    grid['boundary_marker'] = node_marker_avg

    base_pts = points[node_marker_avg == 0]
    epi_pts  = points[np.abs(node_marker_avg - 1) < 0.4]
    lv_pts   = points[np.abs(node_marker_avg - 2) < 0.4]
    rv_pts   = points[np.abs(node_marker_avg - 3) < 0.4]

    print(f"Boundary nodes: base={len(base_pts)}, epi≈{len(epi_pts)}, "
          f"lv≈{len(lv_pts)}, rv≈{len(rv_pts)}")

    p = pv.Plotter(shape=(1, 2))

    p.subplot(0, 0)
    p.add_mesh(grid, scalars='boundary_marker', cmap='Set1',
                show_edges=False, clim=[0, 3])
    p.add_text("Boundary markers\nbase=0, epi=1, lv=2, rv=3", font_size=11)

    p.subplot(0, 1)
    surface = grid.extract_surface()
    p.add_mesh(surface, color='lightgray', opacity=0.2)
    if len(base_pts) > 0:
        p.add_mesh(pv.PolyData(base_pts), color='white', point_size=6,
                    render_points_as_spheres=True, label='base (0)')
    p.add_mesh(pv.PolyData(epi_pts), color='lightblue', point_size=3,
                render_points_as_spheres=True, label='epi (1)')
    p.add_mesh(pv.PolyData(lv_pts), color='salmon', point_size=4,
                render_points_as_spheres=True, label='lv (2)')
    p.add_mesh(pv.PolyData(rv_pts), color='lightgreen', point_size=4,
                render_points_as_spheres=True, label='rv (3)')
    p.add_legend()
    p.add_text("Boundary nodes by marker", font_size=11)

    p.link_views()
    p.show()

def visualise_fibres(points, tets, fibre, sheet, sheet_normal,
                      sample_n=2000, factor=3.0):
    """Show fibre/sheet/sheet-normal arrows in a mid-ventricular cross section."""
    grid = pv.UnstructuredGrid({pv.CellType.TETRA: tets}, points)

    # clip through the middle along the long axis (z-direction for this mesh)
    origin = points.mean(axis=0)
    clipped = grid.clip(normal=[0, 0, 1], origin=origin.tolist())

    # get cell centres of clipped mesh and find nearest original nodes
    cell_centres = np.array(clipped.cell_centers().points)
    from scipy.spatial import cKDTree
    tree = cKDTree(points)
    _, idx = tree.query(cell_centres)
    idx = np.unique(idx)

    if len(idx) > sample_n:
        idx = np.random.choice(idx, sample_n, replace=False)
    sample_pts = points[idx]

    plotter = pv.Plotter(shape=(1, 3))
    surface = grid.extract_surface()

    for i, (vecs, name, color) in enumerate([
        (fibre,        "fibre",        'red'),
        (sheet,        "sheet",        'green'),
        (sheet_normal, "sheet_normal", 'blue'),
    ]):
        cloud = pv.PolyData(sample_pts)
        cloud[name] = vecs[idx]
        arrows = cloud.glyph(orient=name, scale=False, factor=factor)
        plotter.subplot(0, i)
        plotter.add_mesh(surface, color='lightgray', opacity=0.15)
        plotter.add_mesh(clipped, color='lightyellow', opacity=0.2)
        plotter.add_mesh(arrows, color=color)
        plotter.add_text(name, font_size=11)

    plotter.link_views()
    plotter.show()


if __name__ == "__main__":
    import meshio
    from coordinates import (load_dolfin_mesh, check_vertex_consistency,
                              extract_rv_septal_patch, field_path)
    from boundary_tagging import get_ds_frame, tag_boundary_nodes, extract_septal_loop

    case_id = "POP-HT_01-08"
    diastasis_csv = "diastasis_results_popht.csv"
    ds_frame = get_ds_frame(diastasis_csv, case_id)

    xdmf_path = (
        f"/Users/jenny/Google Drive/My Drive/POP-HT/volumetric-meshes/"
        f"{case_id}/{case_id}_DS_frame{ds_frame:03d}.xdmf"
    )
    vtk_dir = (
        f"/Users/jenny/Google Drive/My Drive/POP-HT/fitted-models/"
        f"{case_id}/vtk-meshes"
    )
    tag_dir = (
        f"/Users/jenny/Google Drive/My Drive/POP-HT/volumetric-meshes/"
        f"{case_id}/boundary_tags"
    )
    os.makedirs(tag_dir, exist_ok=True)

    # load mesh
    meshio_mesh = meshio.read(xdmf_path)
    mesh_fenics = load_dolfin_mesh(xdmf_path)
    check_vertex_consistency(mesh_fenics, meshio_mesh.points)
    tets = meshio_mesh.cells_dict["tetra"]
    points = meshio_mesh.points

    # load surfaces
    epi = pv.read(f"{vtk_dir}/{case_id}_EPICARDIAL_{ds_frame:03d}.vtk")
    lv  = pv.read(f"{vtk_dir}/{case_id}_LV_ENDOCARDIAL_{ds_frame:03d}.vtk")
    rv  = pv.read(f"{vtk_dir}/{case_id}_RV_ENDOCARDIAL_{ds_frame:03d}.vtk")

    ordered_septal_loop, _ = extract_septal_loop(rv.points)
    septal_patch, freewall_patch = extract_rv_septal_patch(rv, ordered_septal_loop)

    # build boundary markers and compute fibres
    ab_field = np.load(field_path(tag_dir, case_id, ds_frame, "ab"))

    ffun, base_marker = build_fibre_boundary_markers(
        mesh_fenics, epi, lv, freewall_patch, septal_patch,
        ab_field, ab_base_threshold=0.99
    )
    markers = {"base": base_marker, "lv": 2, "rv": 3, "epi": 1}

    # check all exterior facet markers
    marker_values = set()
    n_exterior = 0
    for facet in dolfin.facets(mesh_fenics):
        if facet.exterior():
            marker_values.add(ffun[facet])
            n_exterior += 1
    print(f"Exterior facets: {n_exterior}, marker values found: {sorted(marker_values)}")

    import dolfin as df

    bm = df.BoundaryMesh(mesh_fenics, "exterior")
    print(f"BoundaryMesh cells: {bm.num_cells()}")
    print(f"Our exterior facets: 97506")
    print(f"ffun marker counts: {[(v, (ffun.array() == v).sum()) for v in [0, 1, 2, 3]]}")

    visualise_fibre_boundary_markers(mesh_fenics, ffun, points, tets)

    fibre, sheet, sheet_normal = compute_fibres(mesh_fenics, ffun, markers)

    # save
    np.save(field_path(tag_dir, case_id, ds_frame, "fibre"),        fibre)
    np.save(field_path(tag_dir, case_id, ds_frame, "sheet"),        sheet)
    np.save(field_path(tag_dir, case_id, ds_frame, "sheet_normal"), sheet_normal)
    print(f"Saved fibre/sheet/sheet_normal to {tag_dir}")

    visualise_fibres(points, tets, fibre, sheet, sheet_normal)