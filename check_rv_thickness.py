import numpy as np
import pyvista as pv
import meshio
from scipy.spatial import cKDTree
from boundary_tagging import get_ds_frame
from coordinates import extract_rv_septal_patch
from find_valve_rings import identify_valve_rings
from boundary_tagging import extract_septal_loop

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

# --- load tet mesh ---
meshio_mesh = meshio.read(xdmf_path)
grid = pv.UnstructuredGrid(
    {pv.CellType.TETRA: meshio_mesh.cells_dict["tetra"]}, meshio_mesh.points
)
print(f"Tet mesh bounds: {grid.bounds}")
print(f"Tet mesh bounding box size: "
      f"{grid.bounds[1]-grid.bounds[0]:.1f} x "
      f"{grid.bounds[3]-grid.bounds[2]:.1f} x "
      f"{grid.bounds[5]-grid.bounds[4]:.1f} mm")

# --- load surfaces ---
epi = pv.read(f"{vtk_dir}/{case_id}_EPICARDIAL_{ds_frame:03d}.vtk")
lv = pv.read(f"{vtk_dir}/{case_id}_LV_ENDOCARDIAL_{ds_frame:03d}.vtk")
rv = pv.read(f"{vtk_dir}/{case_id}_RV_ENDOCARDIAL_{ds_frame:03d}.vtk")
septal_patch, freewall_patch = extract_rv_septal_patch(rv)
print(f"Epi bounds: {epi.bounds}")
print(f"RV free wall bounds: {freewall_patch.bounds}")

# --- raw thickness sample (print every value, not just stats) ---
rv_pts = freewall_patch.points
idx = np.random.choice(len(rv_pts), min(20, len(rv_pts)), replace=False)
sample_pts = rv_pts[idx]

print("\nPer-point thickness check:")
thicknesses = []
for pt in sample_pts:
    cell_id, closest_point = epi.find_closest_cell(pt, return_closest_point=True)
    d = np.linalg.norm(pt - closest_point)
    thicknesses.append(d)
    print(f"  rv point {pt} -> closest epi point {closest_point}, distance={d:.3f}mm")

thicknesses = np.array(thicknesses)
print(f"\nThickness stats: median={np.median(thicknesses):.3f}mm, "
      f"min={thicknesses.min():.3f}mm, max={thicknesses.max():.3f}mm")

# --- raw edge length sample ---
edges = grid.extract_all_edges()
edge_pts = edges.points
lines = edges.lines.reshape(-1, 3)[:, 1:]
edge_lengths = np.linalg.norm(edge_pts[lines[:, 0]] - edge_pts[lines[:, 1]], axis=1)
print(f"\nEdge length stats: median={np.median(edge_lengths):.3f}mm, "
      f"min={edge_lengths.min():.3f}mm, max={edge_lengths.max():.3f}mm, "
      f"n_edges={len(edge_lengths)}")

print(f"\nThinnest-wall / element-size ratio: "
      f"{thicknesses.min()/np.median(edge_lengths):.2f} "
      f"(want >=2-3 for a clean transmural gradient)")

# --- exclude valve-rim samples and recompute ---
ordered_septal_loop, _ = extract_septal_loop(rv.points)
septal_loop_centroid = ordered_septal_loop.mean(axis=0)
lv_labelled, rv_labelled = identify_valve_rings(epi, lv, rv, septal_loop_centroid)

valve_pts = np.vstack([rv_labelled['tricuspid']['points'],
                        rv_labelled['pulmonary']['points']])

valve_tree = cKDTree(valve_pts)
dist_to_valve, _ = valve_tree.query(sample_pts)
away_from_valve = dist_to_valve > 10.0  # mm, exclude near-rim samples

clean_thicknesses = thicknesses[away_from_valve]
print(f"\nExcluding {(~away_from_valve).sum()}/{len(thicknesses)} near-valve samples")
print(f"Clean thickness stats: median={np.median(clean_thicknesses):.3f}mm, "
      f"min={clean_thicknesses.min():.3f}mm")
print(f"Clean ratio: {clean_thicknesses.min()/np.median(edge_lengths):.2f}")