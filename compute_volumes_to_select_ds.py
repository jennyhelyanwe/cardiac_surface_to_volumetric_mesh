import pyvista as pv
import numpy as np
import matplotlib.pyplot as plt
import os
import re
import csv
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def compute_lv_volumes(vtk_dir):
    lv_files = sorted(
        [f for f in os.listdir(vtk_dir) if 'LV_ENDOCARDIAL' in f and f.endswith('.vtk')],
        key=lambda f: int(re.search(r'(\d+)\.vtk$', f).group(1))
    )
    frames, volumes = [], []
    for f in lv_files:
        frame = int(re.search(r'(\d+)\.vtk$', f).group(1))
        mesh = pv.read(os.path.join(vtk_dir, f))
        filled = mesh.fill_holes(hole_size=1000)
        volumes.append(filled.volume)
        frames.append(frame)
    return np.array(frames), np.array(volumes)


def find_es_ds(frames, volumes, smooth_sigma=1.0):
    v = gaussian_filter1d(volumes.astype(float), sigma=smooth_sigma)
    global_min_idx = np.argmin(v)
    v_asc = v[global_min_idx:]
    d2v = np.diff(np.diff(v_asc))

    peaks, props = find_peaks(d2v, prominence=100)

    print(f"  global_min_idx={global_min_idx}")
    print(f"  d2v peaks at frames: {frames[global_min_idx + peaks]}, prominences: {props['prominences']}")

    if len(peaks) >= 2:
        eivr_idx = global_min_idx + peaks[0] + 1
        ds_idx = global_min_idx + peaks[-1]
    elif len(peaks) == 1:
        eivr_idx = global_min_idx
        ds_idx = global_min_idx + peaks[0]
    else:
        eivr_idx = global_min_idx
        ds_idx = global_min_idx + np.argmax(d2v)

    print(f"  End IVR frame={frames[eivr_idx]}, DS frame={frames[ds_idx]}")
    return eivr_idx, ds_idx


def plot_ds_selection(case_id, frames, volumes, eivr_idx, ds_idx, save_dir=None):
    v = gaussian_filter1d(volumes.astype(float), sigma=1.0)
    global_min_idx = np.argmin(v)
    v_asc = v[global_min_idx:]
    d2v = np.diff(np.diff(v_asc))
    d2v_frames = frames[global_min_idx: global_min_idx + len(d2v)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    ax = axes[0]
    ax.plot(frames, volumes / 1000, 'o-', color='steelblue', linewidth=2, markersize=4)
    ax.axvline(frames[eivr_idx], color='tomato', linestyle='--', label=f'End IVR frame {frames[eivr_idx]}')
    ax.axvline(frames[ds_idx], color='seagreen', linestyle='--', label=f'DS frame {frames[ds_idx]}')
    ax.scatter([frames[ds_idx]], [volumes[ds_idx] / 1000], color='seagreen', s=100, zorder=5)
    ax.set_xlabel('Frame'); ax.set_ylabel('LV Volume (ml)')
    ax.set_title(f'{case_id} — Volume curve')
    ax.legend(); ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.plot(d2v_frames, d2v, 'o-', color='mediumpurple', linewidth=2, markersize=4)
    ax2.axvline(frames[eivr_idx], color='tomato', linestyle='--', label=f'End IVR frame {frames[eivr_idx]}')
    ax2.axvline(frames[ds_idx], color='seagreen', linestyle='--', label=f'DS frame {frames[ds_idx]}')
    ax2.set_xlabel('Frame'); ax2.set_ylabel('d²V/dt²')
    ax2.set_title(f'{case_id} — 2nd derivative (ascending limb)')
    ax2.legend(); ax2.grid(True, alpha=0.3)

    plt.suptitle(f'{case_id} — Diastasis selection', fontsize=13, fontweight='bold')
    plt.tight_layout()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, f'{case_id}_diastasis.png'), dpi=150)
    plt.show()


def prompt_correction(frames, eivr_idx, ds_idx):
    print(f"\n  Current: End IVR={frames[eivr_idx]}, DS={frames[ds_idx]}")
    print(f"  Valid frames: {list(frames)}")
    response = input("  Accept? [y] / correct [eivr=N] / [ds=N] / [eivr=N,ds=N]: ").strip().lower()

    if response == 'y' or response == '':
        return eivr_idx, ds_idx

    if 'eivr=' in response:
        eivr_val = int(re.search(r'eivr=(\d+)', response).group(1))
        matches = np.where(frames == eivr_val)[0]
        if len(matches) > 0:
            eivr_idx = matches[0]
        else:
            print(f"  Frame {eivr_val} not found, keeping original")

    if 'ds=' in response:
        ds_val = int(re.search(r'ds=(\d+)', response).group(1))
        matches = np.where(frames == ds_val)[0]
        if len(matches) > 0:
            ds_idx = matches[0]
        else:
            print(f"  Frame {ds_val} not found, keeping original")

    print(f"  Final: End IVR={frames[eivr_idx]}, DS={frames[ds_idx]}")
    return eivr_idx, ds_idx


def save_csv(all_results, diastasis_csv):
    """Save all results to CSV — called after every case."""
    with open(diastasis_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['case_id', 'eivr_frame', 'ds_frame'])
        writer.writeheader()
        for case_id, frames in sorted(all_results.items()):
            writer.writerow({
                'case_id': case_id,
                'eivr_frame': frames['eivr_frame'],
                'ds_frame': frames['ds_frame']
            })
    print(f"  Saved {len(all_results)} cases to {diastasis_csv}")


def save_volume_trace(case_id, frames, volumes, save_dir='volume_traces'):
    """Save the raw LV volume-vs-frame trace for this case, so the full
    waveform (not just the selected DS/EIVR frames) is available later
    for cross-group comparison and reanalysis."""
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, f'{case_id}_lv_volume_trace.csv')
    with open(out_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'lv_volume_mm3'])
        for frame, vol in zip(frames, volumes):
            writer.writerow([frame, vol])
    return out_path


# --- Config ---
data_root = "/Users/jenny/Google Drive/My Drive/POP-HT/fitted-models/"
diastasis_csv = 'diastasis_results_popht.csv'
VOLUME_TRACE_DIR = 'volume_traces'
os.makedirs(VOLUME_TRACE_DIR, exist_ok=True)

# --- Load existing DS/EIVR results ---
all_results = {}
if os.path.exists(diastasis_csv):
    with open(diastasis_csv, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            all_results[row['case_id']] = {
                'eivr_frame': row['eivr_frame'],
                'ds_frame': row['ds_frame']
            }
    print(f"Loaded {len(all_results)} existing cases from CSV")

# --- Determine cases to visit this run ---
# Two independent checks: does this case need DS/EIVR selection, and does
# it need its volume trace saved. A case may need one, both, or neither --
# e.g. a case processed before save_volume_trace existed needs only the
# trace saved, not re-selection.
cases = sorted([c for c in os.listdir(data_root) if c.startswith('POP-HT')])

cases_needing_ds_selection = [c for c in cases if c not in all_results]
cases_needing_volume_trace = [
    c for c in cases
    if not os.path.exists(os.path.join(VOLUME_TRACE_DIR, f'{c}_lv_volume_trace.csv'))
]

print(f"Cases needing DS/EIVR selection: {len(cases_needing_ds_selection)}")
print(f"Cases needing volume trace saved: {len(cases_needing_volume_trace)}")

cases_to_process = sorted(set(cases_needing_ds_selection) | set(cases_needing_volume_trace))
print(f"Total cases to visit this run: {len(cases_to_process)}")

# --- Test mode: just do one case first ---
TEST_MODE = False  # set to True to sanity-check on a single case first
if TEST_MODE:
    cases_to_process = cases_to_process[:1]
    print(f"TEST MODE: processing only {cases_to_process}")

# --- Main loop ---
for case_id in cases_to_process:
    vtk_dir = os.path.join(data_root, case_id, case_id, 'vtk-meshes')
    print(vtk_dir)
    if not os.path.exists(vtk_dir):
        print(f"{case_id}: vtk-meshes not found, skipping")
        continue

    lv_files = [f for f in os.listdir(vtk_dir) if 'LV_ENDOCARDIAL' in f and f.endswith('.vtk')]
    if len(lv_files) == 0:
        print(f"{case_id}: no LV endocardial meshes found, skipping")
        continue

    print(f"\nProcessing {case_id}...")
    try:
        frames, volumes = compute_lv_volumes(vtk_dir)

        # Save the volume trace if not already saved -- independent of
        # whether DS/EIVR selection has already happened for this case
        trace_path = os.path.join(VOLUME_TRACE_DIR, f'{case_id}_lv_volume_trace.csv')
        if not os.path.exists(trace_path):
            save_volume_trace(case_id, frames, volumes, save_dir=VOLUME_TRACE_DIR)
            print(f"  Saved volume trace to {trace_path}")
        else:
            print(f"  Volume trace already saved, skipping")

        # Only run DS/EIVR selection (including the interactive prompt) if
        # this case doesn't already have a confirmed selection
        if case_id not in all_results:
            eivr_idx, ds_idx = find_es_ds(frames, volumes)
            plot_ds_selection(case_id, frames, volumes, eivr_idx, ds_idx, save_dir='diastasis_plots')

            eivr_idx, ds_idx = prompt_correction(frames, eivr_idx, ds_idx)
            plot_ds_selection(case_id, frames, volumes, eivr_idx, ds_idx, save_dir='diastasis_plots')

            # Store as dict — NOT tuple
            all_results[case_id] = {
                'eivr_frame': str(int(frames[eivr_idx])),
                'ds_frame': str(int(frames[ds_idx]))
            }
        else:
            print(f"  DS/EIVR already selected ({all_results[case_id]}), skipping interactive selection")

    except Exception as e:
        print(f"  ERROR: {e}")
        if case_id not in all_results:
            all_results[case_id] = {
                'eivr_frame': 'None',
                'ds_frame': 'None'
            }

    # Save after EVERY case so no work is lost
    save_csv(all_results, diastasis_csv)

print(f"\nDone. {len(all_results)} total cases in CSV.")