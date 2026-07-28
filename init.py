import numpy as np
import pyvista as pv
import os

import gmsh
gmsh.initialize()
print(gmsh.option.getString("General.BuildInfo"))
gmsh.finalize()
quit()

case_id = 'Case0001'
ds_frame = 24  # from our CSV

vtk_dir = f"/Users/jenny/Library/CloudStorage/GoogleDrive-jenny.helyanwe@gmail.com/My Drive/biv-me-data/fitted-models/{case_id}/{case_id}/vtk-meshes/"

frame_str = f"{ds_frame:03d}"
surfaces = {
    'epi':    pv.read(os.path.join(vtk_dir, f"{case_id}_EPICARDIAL_{frame_str}.vtk")),
    'lv_endo': pv.read(os.path.join(vtk_dir, f"{case_id}_LV_ENDOCARDIAL_{frame_str}.vtk")),
    'rv_endo': pv.read(os.path.join(vtk_dir, f"{case_id}_RV_ENDOCARDIAL_{frame_str}.vtk")),
}

for name, mesh in surfaces.items():
    edges = mesh.extract_feature_edges(boundary_edges=True, non_manifold_edges=False,
                                        feature_edges=False, manifold_edges=False)
    print(f"{name}: {mesh.n_points} pts, {mesh.n_cells} cells, {mesh.n_open_edges} open edges, manifold={mesh.is_manifold}")
def count_boundary_loops(mesh):
    edges = mesh.extract_feature_edges(boundary_edges=True, non_manifold_edges=False,
                                        feature_edges=False, manifold_edges=False)
    bodies = edges.split_bodies()
    return len(bodies), bodies

for name, mesh in surfaces.items():
    n_loops, loops = count_boundary_loops(mesh)
    print(f"\n{name}: {n_loops} boundary loops")
    for i, loop in enumerate(loops):
        print(f"  Loop {i}: {loop.n_points} points")
_, loops = count_boundary_loops(surfaces['rv_endo'])
for i, loop in enumerate(loops):
    centroid = np.array(loop.points).mean(axis=0)
    print(f"Loop {i}: {loop.n_points} pts, centroid=({centroid[0]:.1f}, {centroid[1]:.1f}, {centroid[2]:.1f})")

for name in ['lv_endo', 'rv_endo']:
    _, loops = count_boundary_loops(surfaces[name])
    print(f"\n{name}:")
    for i, loop in enumerate(loops):
        centroid = np.array(loop.points).mean(axis=0)
        print(f"  Loop {i}: {loop.n_points} pts, centroid=({centroid[0]:.1f}, {centroid[1]:.1f}, {centroid[2]:.1f})")

colours = ['red', 'green', 'blue']

plotter = pv.Plotter()
plotter.add_mesh(surfaces['rv_endo'], color='lightgrey', opacity=0.3)
_, loops = count_boundary_loops(surfaces['rv_endo'])
for i in [1, 2]:
    centroid = np.array(loops[i].points).mean(axis=0)
    plotter.add_mesh(loops[i], color=colours[i], line_width=8)
    plotter.add_point_labels([centroid], [f'Loop {i} ({loops[i].n_points}pts)'],
                             font_size=14, text_color=colours[i])
plotter.show()

# Visualise all three surfaces together at the base
plotter = pv.Plotter()
plotter.add_mesh(surfaces['epi'],    color='lightblue',  opacity=0.4)
plotter.add_mesh(surfaces['lv_endo'], color='salmon',     opacity=0.4)
plotter.add_mesh(surfaces['rv_endo'], color='lightgreen', opacity=0.4)

# Show all boundary loops
for name, surf in surfaces.items():
    edges = surf.extract_feature_edges(boundary_edges=True, non_manifold_edges=False,
                                        feature_edges=False, manifold_edges=False)
    plotter.add_mesh(edges, color='white', line_width=4)

plotter.show()
quit()
base = "/Users/jenny/Library/CloudStorage/GoogleDrive-jenny.helyanwe@gmail.com/My Drive/biv-me-data/fitted-models/Case0001/Case0001/vtk-meshes/"

files = [f for f in os.listdir(base) if f.endswith('.vtk') and '000' in f]
print(sorted(files))

for f in sorted(files):
    mesh = pv.read(os.path.join(base, f))
    edges = mesh.extract_feature_edges(boundary_edges=True, non_manifold_edges=False,
                                        feature_edges=False, manifold_edges=False)
    print(f"\n{f}")
    print(f"  Points: {mesh.n_points}, Cells: {mesh.n_cells}")
    print(f"  Open edges: {mesh.n_open_edges}")