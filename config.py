import os
from dataclasses import dataclass

@dataclass
class DatasetConfig:
    name: str
    data_root: str          # .../fitted-models/ (biv-me vtk output)
    output_root: str        # where volumetric meshes + digital twin CSVs go
    diastasis_csv: str
    case_prefix: str        # e.g. "Case" or "POP-HT_"

GDRIVE = "/Users/jenny/Library/CloudStorage/GoogleDrive-jenny.helyanwe@gmail.com/My Drive"

CARP = DatasetConfig(
    name="CARP",
    data_root=f"{GDRIVE}/biv-me-data/fitted-models/",
    output_root=f"{GDRIVE}/biv-me-data/volumetric-meshes/",
    diastasis_csv="diastasis_results_carp.csv",
    case_prefix="Case",
)

POPHT = DatasetConfig(
    name="POP-HT",
    data_root=f"{GDRIVE}/POP-HT/fitted-models/",
    output_root=f"{GDRIVE}/POP-HT/volumetric-meshes/",
    diastasis_csv="diastasis_results_popht.csv",
    case_prefix="POP-HT_",
)

DATASETS = {"carp": CARP, "popht": POPHT}

# locations used by the model-input stages and the physcardems export
from pathlib import Path
REPO = Path(__file__).resolve().parent
PHYSCARDEMS = REPO.parent / "physcardems"          # physcardems clone next to this repo
REFERENCE_ACTIVATION = PHYSCARDEMS / "cases" / "rodero_05" / "rodero_05_dolfinx_v2"