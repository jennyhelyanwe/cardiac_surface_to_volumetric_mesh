import os
import csv
import re
import pyvista as pv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# --- Config ---
data_root = "/Users/jenny/Google Drive/My Drive/POP-HT/fitted-models/"
diastasis_csv = "diastasis_results_popht.csv"
reg_path = "./POP-HT_excel_export_20220401023525.xlsx"

# --- Load registry (same join logic as the ECG cohort plot) ---
reg = pd.read_excel(reg_path, sheet_name='Study results')
reg_slim = reg[['Record Id', 'Randomization Id', 'Randomization Group', 'DOB', 'Age', 'BMI']].copy()


def extract_patient_number(case_id_str):
    """POP-HT_01-008 -> 110008, matching Record Id's 110000 + id_number scheme."""
    match = re.search(r'-(\d+)$', case_id_str)  # digits after the LAST hyphen, anchored to end of string
    return 110000 + int(match.group(1)) if match else None


# --- Load diastasis results ---
ds_map = {}
with open(diastasis_csv, 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row['ds_frame'] != 'None':
            ds_map[row['case_id']] = int(row['ds_frame'])

# --- Build case -> group mapping via registry join ---
group_map = {}
for case_id in ds_map:
    record_id = extract_patient_number(case_id)
    match = reg_slim[reg_slim['Record Id'] == record_id]
    if not match.empty:
        group_map[case_id] = match.iloc[0]['Randomization Group']

# --- Debug ---
print(f"ds_map: {len(ds_map)} cases")
print(f"group_map: {len(group_map)} cases matched to registry")
unmatched = set(ds_map.keys()) - set(group_map.keys())
if unmatched:
    print(f"WARNING: {len(unmatched)} cases have a DS frame but no registry match: {sorted(unmatched)}")

# --- Groups ---
group_order = ['Control', 'Intervention']

group_colours = {
    'Control':      '#4FC3F7',   # matches the ECG cohort plot's palette
    'Intervention': '#FFB74D',
}

# --- Collect cases per group ---
groups = {g: [] for g in group_order}
for case_id, group in sorted(group_map.items()):
    if group in groups:
        groups[group].append(case_id)

all_cases = [(g, c) for g in group_order for c in groups[g]]
n_cases = len(all_cases)
present_groups = [g for g in group_order if groups[g]]
print(f"Total cases: {n_cases}, Groups present: {present_groups}")

# What are the ACTUAL unique values in Randomization Group?
print(reg_slim['Randomization Group'].unique())
print(reg_slim['Randomization Group'].value_counts())

# Which case_ids are actually in ds_map, and what group does EACH one belong to?
ds_case_groups = []
for case_id in ds_map:
    record_id = extract_patient_number(case_id)
    match = reg_slim[reg_slim['Record Id'] == record_id]
    if not match.empty:
        ds_case_groups.append(match.iloc[0]['Randomization Group'])

from collections import Counter
print(Counter(ds_case_groups))
print(f"Total DS cases with a group match: {len(ds_case_groups)}")

# --- Functions ---
def load_ds_surfaces(case_id, ds_frame):
    vtk_dir = os.path.join(data_root, case_id, case_id, 'vtk-meshes')
    frame_str = f"{ds_frame:03d}"
    epi = pv.read(os.path.join(vtk_dir, f"{case_id}_EPICARDIAL_{frame_str}.vtk"))
    lv  = pv.read(os.path.join(vtk_dir, f"{case_id}_LV_ENDOCARDIAL_{frame_str}.vtk"))
    rv  = pv.read(os.path.join(vtk_dir, f"{case_id}_RV_ENDOCARDIAL_{frame_str}.vtk"))
    return epi, lv, rv


# --- Layout, targeting a 16:9 aspect ratio for the overall grid ---
target_aspect = 16 / 9
n_cols = int(np.ceil(np.sqrt(n_cases * target_aspect)))
n_rows = int(np.ceil(n_cases / n_cols))

print(f"n_cases={n_cases}, using n_cols={n_cols}, n_rows={n_rows} "
      f"(grid aspect ratio={n_cols/n_rows:.2f}, target={target_aspect:.2f})")
# n_cols = 8
# n_rows = int(np.ceil(n_cases / n_cols))

plotter = pv.Plotter(shape=(n_rows, n_cols), off_screen=True,
                     window_size=(n_cols * 250, n_rows * 250))  # square cells now, since aspect is handled by n_cols/n_rows choice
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

            # Label: case ID (POP-HT doesn't have gestational age readily
            # available in this join -- add back in if you pull it from
            # the registry export separately)
            label = case_id.replace('POP-HT_01-', 'ID ')
            plotter.add_text(label, font_size=8, color='white', position='upper_left')

            # Camera: anterior view, same convention as CARP version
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
fig, ax = plt.subplots(figsize=(16, 9))  # fixed 16:9 figure, image will fill it correctly since the grid itself is now ~16:9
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
    title='Randomization Group',
    title_fontsize=12,
)
legend.get_title().set_color('white')

plt.tight_layout(pad=0.2)
out_path = "cohort_surface_meshes_popht.png"
plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
plt.close()
print(f"Saved to {out_path}")