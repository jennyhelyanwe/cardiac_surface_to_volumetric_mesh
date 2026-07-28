import os
import re
import csv
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============================================================ CONFIG ===
VOLUME_TRACE_DIR = 'volume_traces'
diastasis_csv = 'diastasis_results_popht.csv'
reg_path = "./POP-HT_excel_export_20220401023525.xlsx"
# =========================================================================


def extract_patient_number(case_id_str):
    """POP-HT_01-008 -> 110008, matching Record Id's 110000 + id_number scheme."""
    match = re.search(r'-(\d+)$', case_id_str)
    return 110000 + int(match.group(1)) if match else None


# --- Load registry ---
reg = pd.read_excel(reg_path, sheet_name='Study results')
reg_slim = reg[['Record Id', 'Randomization Group']].copy()

# --- Load DS/EIVR frame selections ---
ds_map = {}
with open(diastasis_csv, 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row['ds_frame'] != 'None':
            ds_map[row['case_id']] = int(row['ds_frame'])

# --- Load all available volume traces, and match to group ---
trace_files = [f for f in os.listdir(VOLUME_TRACE_DIR) if f.endswith('_lv_volume_trace.csv')]

case_traces = {}
case_groups = {}
n_unmatched = 0

for fname in trace_files:
    case_id = fname.replace('_lv_volume_trace.csv', '')
    trace_df = pd.read_csv(os.path.join(VOLUME_TRACE_DIR, fname))
    case_traces[case_id] = trace_df

    record_id = extract_patient_number(case_id)
    match = reg_slim[reg_slim['Record Id'] == record_id]
    if not match.empty:
        case_groups[case_id] = match.iloc[0]['Randomization Group']
    else:
        n_unmatched += 1

print(f"Loaded {len(case_traces)} volume traces")
print(f"Matched to registry: {len(case_groups)}, unmatched: {n_unmatched}")

groups_present = sorted(set(case_groups.values()))
group_colours = {'Control': '#4FC3F7', 'Intervention': '#FFB74D'}

for g in groups_present:
    n_in_group = sum(1 for c in case_groups.values() if c == g)
    print(f"  {g}: {n_in_group} cases with a volume trace")


# --- Plot: two panels, one per group, all traces overlaid, normalised to % of cycle ---
fig, axes = plt.subplots(1, len(groups_present), figsize=(8 * len(groups_present), 5), sharey=True)
if len(groups_present) == 1:
    axes = [axes]

for ax, group in zip(axes, groups_present):
    group_cases = [c for c, g in case_groups.items() if g == group]
    colour = group_colours.get(group, 'gray')

    for case_id in group_cases:
        trace_df = case_traces[case_id]
        frames = trace_df['frame'].to_numpy()
        volumes_ml = trace_df['lv_volume_mm3'].to_numpy() / 1000.0

        # Normalise frame index to % of this case's own cycle length,
        # so cases with different total frame counts overlay on the
        # same x-axis rather than some stretching further than others
        n_frames_total = frames.max() - frames.min()
        if n_frames_total == 0:
            continue
        pct_cycle = 100.0 * (frames - frames.min()) / n_frames_total

        ax.plot(pct_cycle, volumes_ml, color=colour, alpha=0.35, lw=1.0)

        if case_id in ds_map:
            ds_frame = ds_map[case_id]
            ds_idx_matches = np.where(frames == ds_frame)[0]
            if len(ds_idx_matches) > 0:
                ds_idx = ds_idx_matches[0]
                ax.scatter([pct_cycle[ds_idx]], [volumes_ml[ds_idx]], color=colour,
                           s=15, alpha=0.6, zorder=5, edgecolors='black', linewidths=0.3)

    ax.set_title(f"{group} (n={len(group_cases)})", fontsize=13)
    ax.set_xlabel('% of cardiac cycle')
    ax.set_xlim(0, 100)
    ax.grid(True, alpha=0.3)

axes[0].set_ylabel('LV volume (mL)')
fig.suptitle('LV volume traces by randomisation group\n(dots = identified diastasis frame, x-axis normalised to % cycle)',
             fontsize=14)
plt.tight_layout()
plt.savefig('lv_volume_traces_by_group.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\nSaved: {os.path.abspath('lv_volume_traces_by_group.png')}")