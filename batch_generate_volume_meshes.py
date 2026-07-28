import os
import csv
import json
import numpy as np
import pyvista as pv
import tetgen
import meshio

# --- Config ---
# data_root = "/Users/jenny/Library/CloudStorage/GoogleDrive-jenny.helyanwe@gmail.com/My Drive/biv-me-data/fitted-models/"
# output_root = "/Users/jenny/Library/CloudStorage/GoogleDrive-jenny.helyanwe@gmail.com/My Drive/biv-me-data/volumetric-meshes/"
# diastasis_csv = "diastasis_results.csv"

# --- Config ---
data_root = "/Users/jenny/Google Drive/My Drive/POP-HT/fitted-models/"
output_root = "/Users/jenny/Google Drive/My Drive/POP-HT/volumetric-meshes/"
diastasis_csv = "diastasis_results_popht.csv"

os.makedirs(output_root, exist_ok=True)

# Load diastasis results using csv module
with open(diastasis_csv, 'r') as f:
    reader = csv.DictReader(f)
    cases = list(reader)

print(f"Processing {len(cases)} cases")


# --- Functions ---
def load_surfaces(vtk_dir, case_id, frame):
    frame_str = f"{frame:03d}"
    epi = pv.read(os.path.join(vtk_dir, f"{case_id}_EPICARDIAL_{frame_str}.vtk"))
    lv  = pv.read(os.path.join(vtk_dir, f"{case_id}_LV_ENDOCARDIAL_{frame_str}.vtk"))
    rv  = pv.read(os.path.join(vtk_dir, f"{case_id}_RV_ENDOCARDIAL_{frame_str}.vtk"))
    return epi, lv, rv


# def generate_volumetric_mesh(epi, lv, rv, minratio=1.5, mindihedral=10):
#     combined = epi.merge(lv).merge(rv)
#     tet = tetgen.TetGen(combined)
#     tet.tetrahedralize(order=1, mindihedral=mindihedral, minratio=minratio, quality=True)
#     return tet.grid

def generate_volumetric_mesh(epi, lv, rv, minratio=1.5, mindihedral=10, maxvolume=None):
    combined = epi.merge(lv).merge(rv)
    tet = tetgen.TetGen(combined)

    if maxvolume is not None:
        switches = f"pq{minratio}/{mindihedral}a{maxvolume}"
        print(f"DEBUG: using switches string = {switches!r}")
        tet.tetrahedralize(switches=switches)
    else:
        tet.tetrahedralize(order=1, mindihedral=mindihedral, minratio=minratio, quality=True)

    return tet.grid

def mesh_quality(grid):
    points = grid.points
    cells = grid.cells.reshape(-1, 5)[:, 1:]
    aspect_ratios = []
    volumes = []
    for cell in cells:
        pts = points[cell]
        edges = [np.linalg.norm(pts[i] - pts[j])
                 for i in range(4) for j in range(i+1, 4)]
        aspect_ratios.append(max(edges) / min(edges))
        a = pts[1] - pts[0]
        b = pts[2] - pts[0]
        c = pts[3] - pts[0]
        volumes.append(np.dot(a, np.cross(b, c)) / 6.0)
    aspect_ratios = np.array(aspect_ratios)
    volumes = np.array(volumes)
    return {
        'n_nodes': int(grid.n_points),
        'n_cells': int(grid.n_cells),
        'volume_ml': float(grid.volume / 1000),
        'negative_volumes': int((volumes < 0).sum()),
        'ar_mean': float(aspect_ratios.mean()),
        'ar_max': float(aspect_ratios.max()),
        'ar_gt5_pct': float(100 * (aspect_ratios > 5).mean()),
        'ar_gt10_pct': float(100 * (aspect_ratios > 10).mean()),
    }


def save_mesh(grid, out_dir, case_id, frame, label):
    points = grid.points
    cells = grid.cells.reshape(-1, 5)[:, 1:].astype(np.int32)  # h5py needs int32
    mesh_out = meshio.Mesh(
        points=points,
        cells=[("tetra", cells)],
    )
    fname = f"{case_id}_{label}_frame{frame:03d}"
    xdmf_path = os.path.join(out_dir, f"{fname}.xdmf")
    meshio.write(xdmf_path, mesh_out)
    return xdmf_path


# --- Batch loop ---
all_metadata = {}

for row in cases:
    case_id = row['case_id']
    ds_frame = row['ds_frame']
    eivr_frame = row['eivr_frame']

    if not ds_frame:
        print(f"{case_id}: skipping (missing DS frame)")
        continue

    ds_frame = int(ds_frame)
    eivr_frame = int(eivr_frame)

    vtk_dir = os.path.join(data_root, case_id, 'vtk-meshes')
    if not os.path.exists(vtk_dir):
        print(f"{case_id}: vtk-meshes not found, skipping")
        continue

    out_dir = os.path.join(output_root, case_id)
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*50}")
    print(f"Processing {case_id} — DS frame {ds_frame}")

    case_metadata = {
        'case_id': case_id,
        'eivr_frame': eivr_frame,
        'ds_frame': ds_frame,
        'meshes': {}
    }

    if ds_frame <= eivr_frame:
        case_metadata['notes'] = 'non-standard gating — cycle may be wrapped'
        print(f"  Warning: DS ({ds_frame}) <= EIVR ({eivr_frame}) — possible gating issue")

    try:
        # Skip if already processed
        xdmf_check = os.path.join(out_dir, f"{case_id}_DS_frame{ds_frame:03d}.xdmf")
        if os.path.exists(xdmf_check):
            print(f"  Already processed, skipping")
            # Load existing metadata if available
            continue
        print(f"  Generating DS mesh (frame {ds_frame})...")
        epi, lv, rv = load_surfaces(vtk_dir, case_id, ds_frame)
        grid = generate_volumetric_mesh(epi, lv, rv, maxvolume=9.0)
        quality = mesh_quality(grid)
        xdmf_path = save_mesh(grid, out_dir, case_id, ds_frame, 'DS')
        print(f"  DS mesh: {quality['n_cells']} tets, AR mean={quality['ar_mean']:.2f}, "
              f"AR>5: {quality['ar_gt5_pct']:.1f}%, vol={quality['volume_ml']:.1f}ml")
        case_metadata['meshes']['DS'] = {
            'frame': ds_frame,
            'xdmf': xdmf_path,
            'quality': quality
        }

    except Exception as e:
        print(f"  ERROR on DS mesh: {e}")
        case_metadata['meshes']['DS'] = {'error': str(e)}

    # Save metadata after each case
    all_metadata[case_id] = case_metadata
    with open(os.path.join(output_root, 'batch_metadata.json'), 'w') as f:
        json.dump(all_metadata, f, indent=2)

print(f"\n{'='*50}")
print(f"Batch complete. Results saved to {output_root}")

# Summary
print("\nSummary:")
for case_id, meta in all_metadata.items():
    ds_info = meta['meshes'].get('DS', {})
    if 'error' in ds_info:
        print(f"  {case_id}: ERROR — {ds_info['error']}")
    else:
        q = ds_info.get('quality', {})
        print(f"  {case_id}: {q.get('n_cells','?')} tets, "
              f"AR mean={q.get('ar_mean','?'):.2f}, "
              f"vol={q.get('volume_ml','?'):.1f}ml")

