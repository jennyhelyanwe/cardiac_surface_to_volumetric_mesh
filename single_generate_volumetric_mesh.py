import tetgen
import pyvista as pv
import numpy as np
import os
import meshio

case_id = 'Case0001'
ds_frame = 24
frame_str = f"{ds_frame:03d}"
vtk_dir = f"/Users/jenny/Library/CloudStorage/GoogleDrive-jenny.helyanwe@gmail.com/My Drive/biv-me-data/fitted-models/{case_id}/{case_id}/vtk-meshes/"

epi_file  = os.path.join(vtk_dir, f"{case_id}_EPICARDIAL_{frame_str}.vtk")
lv_file   = os.path.join(vtk_dir, f"{case_id}_LV_ENDOCARDIAL_{frame_str}.vtk")
rv_file   = os.path.join(vtk_dir, f"{case_id}_RV_ENDOCARDIAL_{frame_str}.vtk")

# Merge all three surfaces into one pyvista mesh first
epi  = pv.read(epi_file)
lv   = pv.read(lv_file)
rv   = pv.read(rv_file)

# Combine into single surface
combined = epi.merge(lv).merge(rv)
print(f"Combined surface: {combined.n_points} points, {combined.n_cells} cells")
print(f"Open edges: {combined.n_open_edges}")

# Pass to tetgen
tet = tetgen.TetGen(combined)
tet.tetrahedralize(
    order=1,
    mindihedral=10,    # minimum dihedral angle in degrees (default is low)
    minratio=1.5,      # maximum radius-edge ratio (controls aspect ratio)
    quality=True,      # enable quality meshing
    verbose=2          # print quality stats
)
grid = tet.grid
print(f"Volumetric mesh: {grid.n_points} nodes, {grid.n_cells} cells")
grid.plot(show_edges=True)
points = grid.points
cells = grid.cells.reshape(-1, 5)[:, 1:]

extra_quality_check = False
if extra_quality_check:
    aspect_ratios = []
    volumes = []
    for tet in cells:
        pts = points[tet]
        edges = []
        for i in range(4):
            for j in range(i + 1, 4):
                edges.append(np.linalg.norm(pts[i] - pts[j]))
        aspect_ratios.append(max(edges) / min(edges))

        a = pts[1] - pts[0]
        b = pts[2] - pts[0]
        c = pts[3] - pts[0]
        volumes.append(np.dot(a, np.cross(b, c)) / 6.0)

    aspect_ratios = np.array(aspect_ratios)
    volumes = np.array(volumes)

    print(f"Negative volumes: {(volumes < 0).sum()}")
    print(f"\nAspect ratio:")
    print(f"  Mean:  {aspect_ratios.mean():.2f}")
    print(f"  Max:   {aspect_ratios.max():.2f}")
    print(f"  > 5:   {(aspect_ratios > 5).sum()} ({100 * (aspect_ratios > 5).mean():.1f}%)")
    print(f"  > 10:  {(aspect_ratios > 10).sum()} ({100 * (aspect_ratios > 10).mean():.1f}%)")

    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.hist(aspect_ratios, bins=50, color='steelblue', edgecolor='k', linewidth=0.3)
    plt.axvline(5, color='orange', linestyle='--', label='AR=5')
    plt.axvline(10, color='red', linestyle='--', label='AR=10')
    plt.xlabel('Aspect Ratio')
    plt.ylabel('Count')
    plt.title('Element Aspect Ratio')
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.hist(volumes, bins=50, color='seagreen', edgecolor='k', linewidth=0.3)
    plt.xlabel('Volume (mm³)')
    plt.ylabel('Count')
    plt.title('Element Volume')
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('mesh_quality.png', dpi=150)
    plt.show()



print(f"Nodes: {grid.n_points}")
print(f"Cells: {grid.n_cells}")
print(f"Cell types: {np.unique(grid.celltypes)}")  # should be 10 (tetrahedra)

# Check bounds match original surfaces
print(f"\nMesh bounds: {grid.bounds}")
print(f"Epi bounds:  {epi.bounds}")

# Volume check
print(f"\nTotal mesh volume: {grid.volume:.1f} mm³")


# Write to XDMF via meshio
mesh_out = meshio.Mesh(
    points=points,
    cells=[("tetra", cells)],
)

out_dir = "volumetric_meshes"
os.makedirs(out_dir, exist_ok=True)
xdmf_path = os.path.join(out_dir, f"{case_id}_frame{ds_frame:03d}.xdmf")

meshio.write(xdmf_path, mesh_out)
print(f"Saved to {xdmf_path}")

# Verify it reads back correctly in FEniCS
import dolfin
mesh_fenics = dolfin.Mesh()
with dolfin.XDMFFile(xdmf_path) as f:
    f.read(mesh_fenics)
print(f"FEniCS mesh: {mesh_fenics.num_cells()} cells, {mesh_fenics.num_vertices()} vertices")
print(f"Cell size h: min={mesh_fenics.hmin():.2f}mm, max={mesh_fenics.hmax():.2f}mm")
