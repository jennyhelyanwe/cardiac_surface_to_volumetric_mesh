import os
import re
import zipfile
import pandas as pd

# --- Config ---
ZIP_DIR = '/Users/jenny/Google Drive/My Drive/POP-HT/dicoms_zipped'
REG_PATH = './POP-HT_excel_export_20220401023525.xlsx'

# --- Load registry ---
reg = pd.read_excel(REG_PATH, sheet_name='Study results')
reg_slim = reg[['Record Id', 'Randomization Id', 'Randomization Group']].copy()


def extract_patient_number(case_id_str):
    """POP-HT_01-008 -> 110008, matching Record Id's 110000 + id_number scheme."""
    match = re.search(r'-(\d+)$', case_id_str)
    return 110000 + int(match.group(1)) if match else None


# --- Count zipped cases ---
case_zips = sorted([f for f in os.listdir(ZIP_DIR) if f.endswith('.zip')])
case_ids = [f.replace('.zip', '') for f in case_zips]

print(f"Total extracted MRI cases (zipped): {len(case_ids)}")

# --- View coverage per case, checked WITHOUT extracting (zipfile.namelist()) ---
view_patterns = {
    'HLA':      lambda name: 'hla' in name.lower(),
    'VLA':      lambda name: 'vla' in name.lower(),
    'LVOT':     lambda name: 'lvot' in name.lower(),
    'SA_STACK': lambda name: 'sa' in name.lower() and 'stack' in name.lower(),
}

case_records = []
for case_id, zip_name in zip(case_ids, case_zips):
    print('processing ' + case_id)
    zip_path = os.path.join(ZIP_DIR, zip_name)

    with zipfile.ZipFile(zip_path, 'r') as zf:
        # namelist() gives every path inside the zip WITHOUT extracting --
        # series names should appear as directory components or filename
        # substrings, depending on how the zip was built
        names_in_zip = zf.namelist()

    case_views_present = set()
    for view, matcher in view_patterns.items():
        if any(matcher(n) for n in names_in_zip):
            case_views_present.add(view)

    record_id = extract_patient_number(case_id)
    match = reg_slim[reg_slim['Record Id'] == record_id]
    group = match.iloc[0]['Randomization Group'] if not match.empty else None

    case_records.append({
        'case_id': case_id,
        'record_id': record_id,
        'group': group,
        'n_views': len(case_views_present),
        'has_all_views': len(case_views_present) == len(view_patterns),
        'missing_views': sorted(set(view_patterns.keys()) - case_views_present),
    })

cases_df = pd.DataFrame(case_records)

# --- Overall registry match check ---
n_unmatched = cases_df['group'].isna().sum()
if n_unmatched:
    print(f"\nWARNING: {n_unmatched}/{len(cases_df)} cases did not match a registry entry.")

# --- Per-group summary ---
print(f"\n=== Extracted MRI cases by group ===")
print(cases_df['group'].value_counts(dropna=False).to_string())

print(f"\n=== Cases with ALL required views, by group ===")
print(cases_df[cases_df['has_all_views']]['group'].value_counts(dropna=False).to_string())

print(f"\n=== Cases MISSING at least one view, by group ===")
print(cases_df[~cases_df['has_all_views']]['group'].value_counts(dropna=False).to_string())

print(f"\n=== Full per-case breakdown (first 15 rows) ===")
print(cases_df.head(15).to_string(index=False))

cases_df.to_csv('/content/mri_extraction_group_breakdown.csv', index=False)
print(f"\nSaved full breakdown to /content/mri_extraction_group_breakdown.csv")