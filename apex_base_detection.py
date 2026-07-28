import numpy as np
import pyvista as pv


def find_basal_ring(points, lv_labelled, rv_labelled):
    """Basal ring = union of all 4 valve annulus loops (mitral, aortic,
    tricuspid, pulmonary). Returns the combined point set plus a proper
    apex-base axis estimated as the line from the basal centroid through
    the mesh, rather than a PCA guess over the whole boundary surface.
    """
    all_valve_points = np.vstack([
        lv_labelled['mitral']['points'],
        lv_labelled['aortic']['points'],
        rv_labelled['tricuspid']['points'],
        rv_labelled['pulmonary']['points'],
    ])
    basal_centroid = all_valve_points.mean(axis=0)

    print(f"Basal ring: {len(all_valve_points)} nodes across 4 valve loops, "
          f"centroid={basal_centroid}")

    return all_valve_points, basal_centroid


def find_apex_patch(points, lvendo_idx, epi_idx, basal_centroid, patch_radius=5.0):
    """Apex = point on epi+lvendo furthest from the basal centroid
    (a much more reliable anatomical anchor than a PCA axis estimate).
    ab_axis is then the unit vector from apex to basal centroid.
    """
    candidate_idx = np.union1d(lvendo_idx, epi_idx)
    candidate_pts = points[candidate_idx]
    dists_from_base = np.linalg.norm(candidate_pts - basal_centroid, axis=1)
    apex_node = candidate_idx[np.argmax(dists_from_base)]
    apex_xyz = points[apex_node]

    ab_axis = basal_centroid - apex_xyz
    ab_axis = ab_axis / np.linalg.norm(ab_axis)

    all_dists = np.linalg.norm(points - apex_xyz, axis=1)
    patch_idx = np.where(all_dists < patch_radius)[0]
    patch_idx = np.intersect1d(patch_idx, candidate_idx)

    print(f"Apex patch: {len(patch_idx)} nodes within {patch_radius}mm of apex node "
          f"at {apex_xyz}")
    return patch_idx, apex_node, ab_axis


def visualise_ab_endpoints(grid, points, base_points, apex_points, ab_axis):
    plotter = pv.Plotter()
    plotter.add_mesh(grid, style='wireframe', color='lightgray', opacity=0.1)

    plotter.add_mesh(pv.PolyData(base_points), color='gold', point_size=8,
                      render_points_as_spheres=True, label='Base ring')
    plotter.add_mesh(pv.PolyData(apex_points), color='purple', point_size=10,
                      render_points_as_spheres=True, label='Apex patch')

    centre = points.mean(axis=0)
    arrow = pv.Arrow(start=centre - 40*ab_axis, direction=ab_axis, scale=80)
    plotter.add_mesh(arrow, color='black')

    plotter.add_legend()
    plotter.add_text("Apex-base axis — base should sit at the valve plane, "
                      "apex at the ventricular tip", font_size=11)
    plotter.show()

if __name__ == "__main__":
    import meshio
    import pyvista as pv
    from boundary_tagging import get_ds_frame
    from boundary_tagging import extract_septal_loop
    from find_valve_rings import identify_valve_rings

    # --- config for POP-HT_01-08 ---
    case_id = "POP-HT_01-08"
    diastasis_csv = "diastasis_results_popht.csv"

    xdmf_path_template = (
        "/Users/jenny/Google Drive/My Drive/POP-HT/volumetric-meshes/"
        "{case_id}/{case_id}_DS_frame{frame:03d}.xdmf"
    )
    tag_dir_template = (
        "/Users/jenny/Google Drive/My Drive/POP-HT/volumetric-meshes/"
        "{case_id}/boundary_tags"
    )
    vtk_dir_template = (
        "/Users/jenny/Google Drive/My Drive/POP-HT/fitted-models/"
        "{case_id}/vtk-meshes"
    )

    ds_frame = get_ds_frame(diastasis_csv, case_id)
    print(f"{case_id}: using DS frame {ds_frame}")

    xdmf_path = xdmf_path_template.format(case_id=case_id, frame=ds_frame)
    tag_dir = tag_dir_template.format(case_id=case_id)
    vtk_dir = vtk_dir_template.format(case_id=case_id)

    # --- load tet mesh ---
    mesh = meshio.read(xdmf_path)
    points = mesh.points
    cells = mesh.cells_dict["tetra"]
    grid = pv.UnstructuredGrid({pv.CellType.TETRA: cells}, points)

    # --- load boundary tags ---
    epi_idx = np.load(f"{tag_dir}/{case_id}_frame{ds_frame:03d}_epi_nodeidx.npy")
    lvendo_idx = np.load(f"{tag_dir}/{case_id}_frame{ds_frame:03d}_lvendo_nodeidx.npy")
    rvendo_idx = np.load(f"{tag_dir}/{case_id}_frame{ds_frame:03d}_rvendo_nodeidx.npy")

    # --- recompute valve rings on the original surfaces ---
    # (loops are defined on the open biv-me surfaces, not the tet mesh)
    epi = pv.read(f"{vtk_dir}/{case_id}_EPICARDIAL_{ds_frame:03d}.vtk")
    lv = pv.read(f"{vtk_dir}/{case_id}_LV_ENDOCARDIAL_{ds_frame:03d}.vtk")
    rv = pv.read(f"{vtk_dir}/{case_id}_RV_ENDOCARDIAL_{ds_frame:03d}.vtk")

    ordered_septal_loop, septal_indices = extract_septal_loop(rv.points)
    septal_loop_centroid = ordered_septal_loop.mean(axis=0)
    lv_labelled, rv_labelled = identify_valve_rings(epi, lv, rv, septal_loop_centroid)

    # --- find apex/base and visualise ---
    base_points, basal_centroid = find_basal_ring(points, lv_labelled, rv_labelled)
    apex_idx, apex_node, ab_axis = find_apex_patch(
        points, lvendo_idx, epi_idx, basal_centroid
    )

    # save for downstream use in coordinates.py
    np.save(f"{tag_dir}/{case_id}_frame{ds_frame:03d}_base_points.npy", base_points)
    np.save(f"{tag_dir}/{case_id}_frame{ds_frame:03d}_basal_centroid.npy", basal_centroid)
    np.save(f"{tag_dir}/{case_id}_frame{ds_frame:03d}_apexidx.npy", apex_idx)
    np.save(f"{tag_dir}/{case_id}_frame{ds_frame:03d}_ab_axis.npy", ab_axis)
    print(f"Saved base/apex/ab_axis to {tag_dir}")

    visualise_ab_endpoints(grid, points, base_points, points[apex_idx], ab_axis)