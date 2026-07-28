import os
import csv
import pyvista as pv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# --- Config ---
data_root = "/Users/jenny/Library/CloudStorage/GoogleDrive-jenny.helyanwe@gmail.com/My Drive/biv-me-data/fitted-models/"
diastasis_csv = "diastasis_results.csv"
outcomes_csv = "/Users/jenny/Library/CloudStorage/GoogleDrive-jenny.helyanwe@gmail.com/My Drive/biv-me-data/dicoms/CARP_Outcomes.csv"

# --- Load outcomes ---
group_map = {}
gestation_map = {}
with open(outcomes_csv, 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        carp_id = row['CARPID'].strip()
        group = row['Group'].strip()
        gestation = row['Gestation'].strip()
        try:
            carp_int = int(carp_id)
            case_id = f"Case{carp_int:04d}"
            group_map[case_id] = group
            gestation_map[case_id] = gestation if gestation else ''
        except ValueError:
            continue

# --- Load diastasis results ---
ds_map = {}
with open(diastasis_csv, 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        ds_map[row['case_id']] = int(row['ds_frame'])

# --- Debug ---
print(f"group_map: {len(group_map)} cases")
print(f"ds_map: {len(ds_map)} cases")
common = set(group_map.keys()) & set(ds_map.keys())
print(f"Cases in both: {len(common)}")

# --- Groups ---
group_order = [
    'Control',
    'Non-pregnant control',
    'cHTN',
    'PET',
    'PET superimposed on cHTN',
    'FGR',
    'TPTL',
]

group_colours = {
    'Control':                      '#4C9BE8',
    'Non-pregnant control':         '#A8D0F5',
    'cHTN':                         '#E87B4C',
    'PET':                          '#E84C4C',
    'PET superimposed on cHTN':     '#9B2335',
    'FGR':                          '#6DBF6D',
    'TPTL':                         '#B06DBF',
}

# --- Collect cases per group ---
groups = {g: [] for g in group_order}
for case_id, group in sorted(group_map.items()):
    if case_id in ds_map and group in groups:
        groups[group].append(case_id)

all_cases = [(g, c) for g in group_order for c in groups[g]]
n_cases = len(all_cases)
present_groups = [g for g in group_order if groups[g]]
print(f"Total cases: {n_cases}, Groups present: {present_groups}")


# --- Functions ---
def load_ds_surfaces(case_id, ds_frame):
    vtk_dir = os.path.join(data_root, case_id, case_id, 'vtk-meshes')
    frame_str = f"{ds_frame:03d}"
    epi = pv.read(os.path.join(vtk_dir, f"{case_id}_EPICARDIAL_{frame_str}.vtk"))
    lv  = pv.read(os.path.join(vtk_dir, f"{case_id}_LV_ENDOCARDIAL_{frame_str}.vtk"))
    rv  = pv.read(os.path.join(vtk_dir, f"{case_id}_RV_ENDOCARDIAL_{frame_str}.vtk"))
    return epi, lv, rv


# --- Layout ---
n_cols = 8
n_rows = int(np.ceil(n_cases / n_cols))

plotter = pv.Plotter(shape=(n_rows, n_cols), off_screen=True,
                     window_size=(n_cols * 250, n_rows * 280))
plotter.background_color = '#1a1a2e'

# --- Plot hearts ---
idx = 0
for group in group_order:
    cases = groups[group]
    if not cases:
        continue
    colour = group_colours[group]

    for case_id in cases:
        row = idx // n_cols
        col = idx % n_cols
        plotter.subplot(row, col)

        ds_frame = ds_map[case_id]
        try:
            epi, lv, rv = load_ds_surfaces(case_id, ds_frame)

            # Centre
            centroid = np.array(epi.points).mean(axis=0)
            epi.points -= centroid
            lv.points  -= centroid
            rv.points  -= centroid

            plotter.add_mesh(epi, color=colour,    opacity=0.5, smooth_shading=True)
            plotter.add_mesh(lv,  color='#ffffff', opacity=0.7, smooth_shading=True)
            plotter.add_mesh(rv,  color='#dddddd', opacity=0.6, smooth_shading=True)

            # Label: case number + gestational age
            gestation = gestation_map.get(case_id, '')
            carp_int = int(case_id.replace('Case', ''))
            label = f"Case {carp_int:04d}"
            if gestation:
                label += f"\n{gestation}w"
            plotter.add_text(label, font_size=8, color='white', position='upper_left')

            # Camera: point from RV side to show both ventricles
            # Anterior view — looking at the heart from the front
            # Elevation brings us slightly above, azimuth rotates to show both ventricles
            plotter.camera_position = 'xz'
            plotter.camera.azimuth = 45
            plotter.camera.elevation = 20
            plotter.camera.zoom(1.4)

        except Exception as e:
            print(f"  Could not load {case_id}: {e}")
            plotter.add_text(f"{case_id}\nERROR", font_size=8,
                           color='red', position='upper_left')
        idx += 1

# Fill remaining blank subplots
while idx < n_rows * n_cols:
    row = idx // n_cols
    col = idx % n_cols
    plotter.subplot(row, col)
    idx += 1

# --- Screenshot ---
pv_img = plotter.screenshot(return_img=True)
plotter.close()

# --- Add legend with matplotlib ---
fig, ax = plt.subplots(figsize=(n_cols * 2.5, n_rows * 2.8 + 0.6))
fig.patch.set_facecolor('#1a1a2e')
ax.set_facecolor('#1a1a2e')
ax.imshow(pv_img)
ax.axis('off')

patches = [
    mpatches.Patch(color=group_colours[g], label=f"{g} (n={len(groups[g])})")
    for g in present_groups
]
legend = ax.legend(
    handles=patches,
    loc='lower right',
    fontsize=11,
    framealpha=0.7,
    facecolor='#1a1a2e',
    edgecolor='white',
    labelcolor='white',
    title='Group',
    title_fontsize=12,
)
legend.get_title().set_color('white')

plt.tight_layout(pad=0.2)
out_path = "cohort_surface_meshes.png"
plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
plt.close()
print(f"Saved to {out_path}")