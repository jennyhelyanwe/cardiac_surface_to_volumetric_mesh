"""
Voxelise a BiV tet mesh (+ tm/ab UVC fields) onto the regular-grid .alg format
used by sim-based-inf-clin.

Column layout produced (indices match what qrs_matching/twave_matching read
for the 'oxdataset' branch):
  0,1,2   x, y, z          -- voxel centre coords, INTEGER, micrometres
  3,4,5   dx/2, dy/2, dz/2 -- half-spacing, INTEGER, micrometres (uniform)
  6       surface_info_field -- 0 = LV endo voxel, 1 = RV endo voxel, -1 = neither
  7,8,9   placeholders (0) -- GPU monodomain-solver-only fields, unused by this pipeline
  10      trans            -- transmural coord, 0 (endo) -> 1 (epi)
  11      placeholder (0)  -- as above
  12      apexb            -- apex(0) -> base(1) normalised coord

NOTE: columns 7,8,9,11 are only zero-padded to keep the column *positions*
identical to what qrs_matching.py / twave_matching.py index into (alg[6],
alg[10], alg[12]). If you'd rather not carry dummy columns, drop them here
and change those three index constants in the upstream scripts instead.
"""
import numpy as np
import pyvista as pv
import meshio
from scipy.spatial import cKDTree
from boundary_tagging import get_ds_frame

# ---------------------------------------------------------------- CONFIG ---
case_id = "POP-HT_01-08"
diastasis_csv = "diastasis_results_popht.csv"
ds_frame = get_ds_frame(diastasis_csv, case_id)
print(f"{case_id}: DS frame {ds_frame}")
DIR = f"/Users/jenny/Google Drive/My Drive/POP-HT/volumetric-meshes/"
MESH_PATH = DIR + f"{case_id}/{case_id}_DS_frame{ds_frame:03d}_with_fields.xdmf"  # anything meshio/pyvista can read (.xdmf, .vtu, .vtk, .msh)
TM_FIELD_NAME = "tm_cobiveco"                        # your existing UVC transmural field name
AB_FIELD_NAME = "ab"                        # your existing UVC apex-base field name

# Boundary marker array + the integer codes you use for LV/RV endocardium
# (from your biv-me_to_volumetric_mesh boundary marker work). Can be a
# per-vertex point_data array, or per-facet if you extract the surface first.
BOUNDARY_MARKER_FIELD_NAME = "boundary_markers"
LV_ENDO_MARKER = 1     # <-- set to your actual marker integers
RV_ENDO_MARKER = 2

MESH_UNITS_ARE_MM = True     # set False if your mesh is already in um
DX_UM = 2000                 # voxel edge length in micrometres (2mm, matches repo convention)
ENDO_TM_THRESHOLD = 0.15     # only voxels with tm below this are candidate endo voxels
ENDO_MAX_DIST_UM = DX_UM * 1.5  # max distance to nearest marked endo node to accept the label

OUTPUT_ALG_PATH = DIR + f"{case_id}/{case_id}_voxelised.alg"
# -----------------------------------------------------------------------------


def load_mesh(path):
    meshio_mesh = meshio.read(path)
    print(meshio_mesh.point_data)
    for name in (TM_FIELD_NAME, AB_FIELD_NAME, BOUNDARY_MARKER_FIELD_NAME):
        if name not in meshio_mesh.point_data:
            raise KeyError(
                f"'{name}' not found in mesh point_data: {list(meshio_mesh.point_data.keys())}"
            )

    mesh = pv.from_meshio(meshio_mesh)
    return mesh


def to_um(points_mm_or_um):
    return points_mm_or_um * 1000.0 if MESH_UNITS_ARE_MM else points_mm_or_um


def build_regular_grid(mesh_um, dx_um):
    b = mesh_um.bounds  # xmin,xmax,ymin,ymax,zmin,zmax in um
    xs = np.arange(b[0], b[1] + dx_um, dx_um)
    ys = np.arange(b[2], b[3] + dx_um, dx_um)
    zs = np.arange(b[4], b[5] + dx_um, dx_um)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    grid_points = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    return grid_points


def voxelise(mesh):
    # Work in micrometres throughout so voxel coords come out as integers directly
    mesh_um = mesh.copy()
    mesh_um.points = to_um(mesh.points)

    grid_points = build_regular_grid(mesh_um, DX_UM)
    grid_cloud = pv.PolyData(grid_points)

    sampled = grid_cloud.sample(mesh_um)
    valid_mask = np.asarray(sampled["vtkValidPointMask"]).astype(bool)

    xyz_vox = grid_points[valid_mask]
    tm_vox = np.asarray(sampled[TM_FIELD_NAME])[valid_mask]
    ab_vox = np.asarray(sampled[AB_FIELD_NAME])[valid_mask]

    print(f"{len(grid_points)} candidate voxels -> {valid_mask.sum()} kept inside myocardium")
    return xyz_vox, tm_vox, ab_vox

def label_endocardium_from_markers(mesh, xyz_vox_um, dx_um):
    markers = np.asarray(mesh.point_data[BOUNDARY_MARKER_FIELD_NAME])
    pts_um = to_um(mesh.points)

    lv_pts = pts_um[markers == LV_ENDO_MARKER]
    rv_pts = pts_um[markers == RV_ENDO_MARKER]

    lv_tree, rv_tree = cKDTree(lv_pts), cKDTree(rv_pts)
    d_lv, _ = lv_tree.query(xyz_vox_um)
    d_rv, _ = rv_tree.query(xyz_vox_um)

    # "touching the surface" = within one voxel's own size, not a fraction
    # of anatomy. This is a grid-resolution constant, not a wall-thickness one.
    voxel_diagonal_um = dx_um * np.sqrt(3)   # ~3464 for dx=2000
    within_range = np.minimum(d_lv, d_rv) <= voxel_diagonal_um / 2

    surface_info_field = np.full(len(xyz_vox_um), -1, dtype=int)
    label = np.where(d_lv <= d_rv, 0, 1)
    surface_info_field[within_range] = label[within_range]

    print(f"LV endo voxels: {(surface_info_field == 0).sum()}, "
          f"RV endo voxels: {(surface_info_field == 1).sum()}, "
          f"non-endo voxels: {(surface_info_field == -1).sum()}")
    return surface_info_field


def label_endocardium(mesh, xyz_vox_um, tm_vox):
    markers = np.asarray(mesh.point_data[BOUNDARY_MARKER_FIELD_NAME])
    pts_um = to_um(mesh.points)

    lv_pts = pts_um[markers == LV_ENDO_MARKER]
    rv_pts = pts_um[markers == RV_ENDO_MARKER]
    if len(lv_pts) == 0 or len(rv_pts) == 0:
        raise ValueError("No nodes found for one of the endo markers - check LV_ENDO_MARKER/RV_ENDO_MARKER")

    lv_tree, rv_tree = cKDTree(lv_pts), cKDTree(rv_pts)

    surface_info_field = np.full(len(xyz_vox_um), -1, dtype=int)
    candidate_idx = np.where(tm_vox < ENDO_TM_THRESHOLD)[0]
    cand_xyz = xyz_vox_um[candidate_idx]

    d_lv, _ = lv_tree.query(cand_xyz)
    d_rv, _ = rv_tree.query(cand_xyz)

    within_range = np.minimum(d_lv, d_rv) <= ENDO_MAX_DIST_UM
    label = np.where(d_lv <= d_rv, 0, 1)
    surface_info_field[candidate_idx[within_range]] = label[within_range]

    print(f"LV endo voxels: {(surface_info_field == 0).sum()}, "
          f"RV endo voxels: {(surface_info_field == 1).sum()}, "
          f"non-endo voxels: {(surface_info_field == -1).sum()}")
    return surface_info_field


def write_alg(path, xyz_vox_um, tm_vox, ab_vox, surface_info_field, dx_um):
    xs = np.round(xyz_vox_um[:, 0]).astype(np.int64)
    ys = np.round(xyz_vox_um[:, 1]).astype(np.int64)
    zs = np.round(xyz_vox_um[:, 2]).astype(np.int64)
    half = np.full(len(xs), int(dx_um / 2), dtype=np.int64)
    zeros = np.zeros(len(xs))

    columns = [xs, ys, zs, half, half, half,      # 0-5: geometry
               surface_info_field,                 # 6
               zeros, zeros, zeros,                # 7,8,9: unused GPU-solver placeholders
               tm_vox,                             # 10
               zeros,                               # 11: unused placeholder
               ab_vox]                             # 12

    with open(path, "w") as f:
        for i in range(len(xs)):
            f.write(",".join(str(col[i]) for col in columns) + "\n")

    print(f"Wrote {len(xs)} voxels to {path}")


if __name__ == "__main__":
    mesh = load_mesh(MESH_PATH)
    xyz_vox_um, tm_vox, ab_vox = voxelise(mesh)
    # old: surface_info_field = label_endocardium(mesh, xyz_vox_um, tm_vox)
    surface_info_field = label_endocardium_from_markers(mesh, xyz_vox_um, DX_UM)
    write_alg(OUTPUT_ALG_PATH, xyz_vox_um, tm_vox, ab_vox, surface_info_field, DX_UM)