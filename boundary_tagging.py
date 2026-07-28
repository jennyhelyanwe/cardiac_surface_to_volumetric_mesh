"""
Recover epi / lvendo / rvendo node indices on a volumetric tet mesh by
matching back against the original biv-me surface VTKs. TetGen preserves
boundary node coordinates exactly (it only adds new interior nodes), so
nearest-neighbour matching with a tight tolerance is reliable.
"""

import os
import numpy as np
import pyvista as pv
import meshio
from scipy.spatial import cKDTree


def load_tet_mesh_points(xdmf_path):
    """Load just the node coordinates from the saved tet mesh, in the
    same order used when it was written (meshio preserves point order)."""
    mesh = meshio.read(xdmf_path)
    return mesh.points


def load_original_surfaces(vtk_dir, case_id, frame):
    frame_str = f"{frame:03d}"
    epi = pv.read(os.path.join(vtk_dir, f"{case_id}_EPICARDIAL_{frame_str}.vtk"))
    lv  = pv.read(os.path.join(vtk_dir, f"{case_id}_LV_ENDOCARDIAL_{frame_str}.vtk"))
    rv  = pv.read(os.path.join(vtk_dir, f"{case_id}_RV_ENDOCARDIAL_{frame_str}.vtk"))
    return epi, lv, rv


def tag_boundary_nodes(tet_points, epi, lv, rv, tol=1e-4):
    """For each original surface, find the matching node index in the
    volumetric mesh. Raises if any surface point can't be matched within
    tolerance — that indicates TetGen moved/merged boundary nodes, which
    would silently corrupt the boundary condition setup downstream."""
    tree = cKDTree(tet_points)

    def match(surface, name):
        dist, idx = tree.query(surface.points, k=1)
        bad = dist > tol
        if bad.any():
            raise ValueError(
                f"[{name}] {bad.sum()}/{len(surface.points)} surface points "
                f"had no exact match in the tet mesh (max dist {dist.max():.4f}mm, "
                f"tol={tol}mm). TetGen may have welded duplicate/near-duplicate "
                f"boundary points — check combined.n_open_edges and merge "
                f"tolerance in single_generate_volumetric_mesh.py."
            )
        unique_idx = np.unique(idx)
        print(f"[{name}] {len(surface.points)} surface pts -> "
              f"{len(unique_idx)} unique tet-mesh node indices")
        return unique_idx

    return {
        "epi": match(epi, "epi"),
        "lvendo": match(lv, "lvendo"),
        "rvendo": match(rv, "rvendo"),
    }


def save_boundary_tags(tags, out_dir, case_id, frame):
    """Save as plain .npy for now (fast to load in coordinates.py).
    We'll convert to the Cardiac-Digital-Twin-Pregnancy CSV naming
    convention in export_digital_twin.py at the end of the pipeline."""
    os.makedirs(out_dir, exist_ok=True)
    for name, idx in tags.items():
        path = os.path.join(out_dir, f"{case_id}_frame{frame:03d}_{name}_nodeidx.npy")
        np.save(path, idx)
        print(f"Saved {path} ({len(idx)} nodes)")

import csv

def get_ds_frame(diastasis_csv, case_id):
    with open(diastasis_csv, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['case_id'] == case_id:
                ds_frame = row['ds_frame']
                if not ds_frame or ds_frame == 'None':
                    raise ValueError(
                        f"{case_id} has no valid ds_frame in {diastasis_csv} "
                        f"(value was {ds_frame!r}) — check diastasis detection "
                        f"completed successfully for this case."
                    )
                return int(ds_frame)
    raise ValueError(f"{case_id} not found in {diastasis_csv}")

def extract_septal_loop(rv_points, closure_tol=3.0, verbose=True):
    """Extract the RV septal contour from biv-me's duplicate boundary
    points (shared edge between the septal and free-wall patches).

    Validates that the duplicates form a single closed loop by chaining
    nearest neighbours start-to-end. Raises if they don't, rather than
    silently returning a broken/multi-loop result downstream.

    Returns
    -------
    ordered_loop : (N, 3) array, points in loop order (so you can also
                   draw it as a line/tube, not just a scatter)
    dup_indices  : (N,) array, original rv_points indices of the loop
    """
    tree = cKDTree(rv_points)
    dist, idx = tree.query(rv_points, k=2)
    dup_mask = dist[:, 1] == 0.0
    dup_indices = np.where(dup_mask)[0]
    loop_points = rv_points[dup_mask]
    n = len(loop_points)

    if n == 0:
        raise ValueError("No duplicate points found — no septal loop detected.")

    # chain points by nearest-neighbour walk
    loop_tree = cKDTree(loop_points)
    visited = np.zeros(n, dtype=bool)
    current = 0
    visited[current] = True
    chain = [current]
    for _ in range(n - 1):
        dist_n, idx_n = loop_tree.query(loop_points[current], k=n)
        next_pt = next((i for d, i in zip(dist_n, idx_n) if not visited[i]), None)
        if next_pt is None:
            break
        visited[next_pt] = True
        chain.append(next_pt)
        current = next_pt

    n_chained = len(chain)
    closure_gap = np.linalg.norm(loop_points[chain[-1]] - loop_points[chain[0]])
    is_single_loop = (n_chained == n) and (closure_gap < closure_tol)

    if verbose:
        print(f"Septal loop: {n} duplicate points, chained {n_chained}/{n}, "
              f"closure gap {closure_gap:.2f}mm (tol {closure_tol}mm)")

    if not is_single_loop:
        raise ValueError(
            f"Septal loop check failed: chained {n_chained}/{n} points, "
            f"closure gap {closure_gap:.2f}mm exceeds tolerance {closure_tol}mm. "
            f"This may indicate multiple disconnected seams (e.g. septal "
            f"contour + valve ring) rather than a single septal boundary — "
            f"inspect with visualise_septal_loop() before trusting this result."
        )

    ordered_loop = loop_points[chain]
    ordered_indices = dup_indices[chain]
    return ordered_loop, ordered_indices


def visualise_septal_loop(rv, ordered_loop):
    """Quick visual check: draws the loop as a connected tube (not a
    scatter) on top of the RV surface, colour-graded along its length
    so you can see the chain order is sane (no jumps/zigzags)."""
    plotter = pv.Plotter()
    plotter.add_mesh(rv, color='lightgreen', opacity=0.4)

    loop_poly = pv.PolyData(ordered_loop)
    n = len(ordered_loop)
    lines = np.hstack([[2, i, i + 1] for i in range(n - 1)] + [[2, n - 1, 0]])
    loop_poly.lines = lines
    loop_poly['order'] = np.arange(n)

    tube = loop_poly.tube(radius=0.4)
    plotter.add_mesh(tube, scalars='order', cmap='viridis',
                      show_scalar_bar=True, scalar_bar_args={'title': 'Loop order'})
    plotter.add_text("Septal loop — colour = walk order (should be smooth, no jumps)",
                      font_size=11)
    plotter.show()

def visualise_tags(case_id, ds_frame, xdmf_path):
    xdmf_path = f"/Users/jenny/Google Drive/My Drive/POP-HT/volumetric-meshes/{case_id}/{case_id}_DS_frame{ds_frame:03d}.xdmf"
    tag_dir = f"/Users/jenny/Google Drive/My Drive/POP-HT/volumetric-meshes/{case_id}/boundary_tags"

    # --- load tet mesh ---
    mesh = meshio.read(xdmf_path)
    points = mesh.points
    cells = mesh.cells_dict["tetra"]
    grid = pv.UnstructuredGrid({pv.CellType.TETRA: cells}, points)

    # --- load tags ---
    epi_idx = np.load(f"{tag_dir}/{case_id}_frame{ds_frame:03d}_epi_nodeidx.npy")
    lvendo_idx = np.load(f"{tag_dir}/{case_id}_frame{ds_frame:03d}_lvendo_nodeidx.npy")
    rvendo_idx = np.load(f"{tag_dir}/{case_id}_frame{ds_frame:03d}_rvendo_nodeidx.npy")

    print(f"epi: {len(epi_idx)}, lvendo: {len(lvendo_idx)}, rvendo: {len(rvendo_idx)}")

    # sanity check: any node tagged as more than one surface?
    overlap_epi_lv = np.intersect1d(epi_idx, lvendo_idx)
    overlap_epi_rv = np.intersect1d(epi_idx, rvendo_idx)
    overlap_lv_rv = np.intersect1d(lvendo_idx, rvendo_idx)
    print(f"Overlaps — epi/lv: {len(overlap_epi_lv)}, epi/rv: {len(overlap_epi_rv)}, "
          f"lv/rv: {len(overlap_lv_rv)}")

    # --- build a scalar field over all nodes: 0=interior, 1=epi, 2=lvendo, 3=rvendo ---
    tag_field = np.zeros(grid.n_points, dtype=int)
    tag_field[epi_idx] = 1
    tag_field[lvendo_idx] = 2
    tag_field[rvendo_idx] = 3
    grid["surface_tag"] = tag_field

    # --- visualise: show the volume faintly, tagged nodes as colored points ---
    plotter = pv.Plotter()
    plotter.add_mesh(grid, style='wireframe', color='lightgray', opacity=0.15)

    for tag_val, name, colour in [(1, "Epicardium", "lightblue"),
                                  (2, "LV endo", "salmon"),
                                  (3, "RV endo", "lightgreen")]:
        pts = points[tag_field == tag_val]
        cloud = pv.PolyData(pts)
        plotter.add_mesh(cloud, color=colour, point_size=6,
                         render_points_as_spheres=True, label=name)

    plotter.add_legend()
    plotter.add_text(f"{case_id} frame {ds_frame:03d} — boundary tags on volumetric mesh",
                     font_size=12)
    plotter.show()

if __name__ == "__main__":
    # --- Config for POP-HT_01-08 ---
    case_id = "POP-HT_01-08"
    diastasis_csv = "diastasis_results_popht.csv"

    vtk_dir = f"/Users/jenny/Google Drive/My Drive/POP-HT/fitted-models/{case_id}/vtk-meshes"
    ds_frame = get_ds_frame(diastasis_csv, case_id)
    print(f"{case_id}: using DS frame {ds_frame}")

    xdmf_path = f"/Users/jenny/Google Drive/My Drive/POP-HT/volumetric-meshes/{case_id}/{case_id}_DS_frame{ds_frame:03d}.xdmf"
    out_dir = f"/Users/jenny/Google Drive/My Drive/POP-HT/volumetric-meshes/{case_id}/boundary_tags"

    tet_points = load_tet_mesh_points(xdmf_path)
    epi, lv, rv = load_original_surfaces(vtk_dir, case_id, ds_frame)
    tags = tag_boundary_nodes(tet_points, epi, lv, rv)
    save_boundary_tags(tags, out_dir, case_id, ds_frame)

    rv = load_original_surfaces(vtk_dir, case_id, ds_frame)[2]  # rv surface
    tree = cKDTree(rv.points)
    dist, idx = tree.query(rv.points, k=2)  # nearest neighbour excluding self
    nearest_other = dist[:, 1]
    print(f"RV surface self-distances: min={nearest_other.min():.6f}, "
          f"count < 0.01mm: {(nearest_other < 0.01).sum()}, "
          f"count < 0.001mm: {(nearest_other < 0.001).sum()}")

    import numpy as np
    from scipy.spatial import cKDTree

    tree = cKDTree(rv.points)
    dist, idx = tree.query(rv.points, k=2)
    dup_mask = dist[:, 1] == 0.0
    dup_points = rv.points[dup_mask]

    centroid = rv.points.mean(axis=0)

    visualise_tags(case_id, ds_frame, xdmf_path)
    ordered_loop, septal_indices = extract_septal_loop(rv.points)
    visualise_septal_loop(rv, ordered_loop)




