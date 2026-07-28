import numpy as np
import pyvista as pv
from boundary_tagging import extract_septal_loop

def extract_boundary_loops(surface):
    """Find all distinct open-edge boundary loops on a surface mesh —
    same approach as init.py's count_boundary_loops, generalised."""
    edges = surface.extract_feature_edges(
        boundary_edges=True, non_manifold_edges=False,
        feature_edges=False, manifold_edges=False
    )
    bodies = edges.split_bodies()
    loops = []
    for body in bodies:
        pts = np.array(body.points)
        loops.append({
            "points": pts,
            "n_points": len(pts),
            "centroid": pts.mean(axis=0),
        })
    return loops


def identify_valve_rings(epi, lv, rv, septal_loop_centroid):
    """LV: 2 loops -> mitral (larger), aortic (smaller).
    RV: 3 loops -> septal contour (matches septal_loop_centroid),
        tricuspid (larger), pulmonary (smaller).
    The septal loop is excluded from the valve/basal ring set — it's an
    internal seam, not part of the basal plane.
    """
    lv_loops = extract_boundary_loops(lv)
    rv_loops = extract_boundary_loops(rv)

    lv_loops_sorted = sorted(lv_loops, key=lambda l: l['n_points'], reverse=True)
    lv_labelled = {'mitral': lv_loops_sorted[0], 'aortic': lv_loops_sorted[1]}

    # identify the septal loop among the 3 RV loops by proximity to the
    # known septal contour centroid, rather than by size (more robust)
    dists_to_septum = [np.linalg.norm(l['centroid'] - septal_loop_centroid)
                        for l in rv_loops]
    septal_match_idx = int(np.argmin(dists_to_septum))
    rv_valve_loops = [l for i, l in enumerate(rv_loops) if i != septal_match_idx]

    if len(rv_valve_loops) != 2:
        print(f"WARNING: after excluding septal loop, expected 2 RV valve "
              f"loops, found {len(rv_valve_loops)} — inspect visually")

    rv_valve_sorted = sorted(rv_valve_loops, key=lambda l: l['n_points'], reverse=True)
    rv_labelled = {'tricuspid': rv_valve_sorted[0], 'pulmonary': rv_valve_sorted[1]}

    print(f"LV: mitral={lv_labelled['mitral']['n_points']}pts, "
          f"aortic={lv_labelled['aortic']['n_points']}pts")
    print(f"RV: tricuspid={rv_labelled['tricuspid']['n_points']}pts, "
          f"pulmonary={rv_labelled['pulmonary']['n_points']}pts, "
          f"septal loop excluded ({rv_loops[septal_match_idx]['n_points']}pts)")

    return lv_labelled, rv_labelled


def visualise_valve_rings(epi, lv, rv, lv_labelled, rv_labelled):
    plotter = pv.Plotter()
    plotter.add_mesh(epi, color='lightblue', opacity=0.15)
    plotter.add_mesh(lv, color='salmon', opacity=0.15)
    plotter.add_mesh(rv, color='lightgreen', opacity=0.15)

    colours = {
        'mitral': 'gold',
        'aortic': 'purple',
        'tricuspid': 'cyan',
        'pulmonary': 'magenta',
    }

    for name, loop in {**lv_labelled, **rv_labelled}.items():
        cloud = pv.PolyData(loop['points'])
        plotter.add_mesh(cloud, color=colours[name], point_size=10,
                          render_points_as_spheres=True, label=name)

    plotter.add_legend()
    plotter.add_text("Valve rings — mitral, aortic, tricuspid, pulmonary",
                      font_size=11)
    plotter.show()


if __name__ == "__main__":
    case_id = "POP-HT_01-08"
    ds_frame = 10
    vtk_dir = f"/Users/jenny/Google Drive/My Drive/POP-HT/fitted-models/{case_id}/vtk-meshes"

    epi = pv.read(f"{vtk_dir}/{case_id}_EPICARDIAL_{ds_frame:03d}.vtk")
    lv = pv.read(f"{vtk_dir}/{case_id}_LV_ENDOCARDIAL_{ds_frame:03d}.vtk")
    rv = pv.read(f"{vtk_dir}/{case_id}_RV_ENDOCARDIAL_{ds_frame:03d}.vtk")

    ordered_septal_loop, septal_indices = extract_septal_loop(rv.points)
    septal_loop_centroid = ordered_septal_loop.mean(axis=0)

    lv_labelled, rv_labelled = identify_valve_rings(epi, lv, rv, septal_loop_centroid)
    visualise_valve_rings(epi, lv, rv, lv_labelled, rv_labelled)