"""Shared by the model-input stages (surface_regions, fibres_ldrb, activation,
export_physcardems) and run_pipeline.py: case paths, standard arguments, label codes.
No FEniCS imports, so it works in either conda environment.

Inputs from the earlier (legacy) stages are read from <case>/boundary_tags/;
everything the new stages write goes to <case>/model_inputs/, named
<case>_frame<NNN>_<name>.<ext>, in the input (TetGen) node and cell ordering, in mm.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import meshio
import numpy as np

from config import DATASETS, REPO, PHYSCARDEMS
from boundary_tagging import get_ds_frame

# boundary face labels (same values as physcardems' facet tags)
FACE_TAGS = {"LV": 30, "RV": 20, "EPI": 40}
# cell labels: myocardium and one-element valve rings
TISSUE_TAGS = {"LV myo": 1, "RV myo": 2, "mitral ring": 7, "tricuspid ring": 8,
               "aortic ring": 9, "pulmonary ring": 10}
VALVES = ("mitral", "aortic", "tricuspid", "pulmonary")


@dataclass
class CasePaths:
    dataset: str
    case: str
    frame: int
    mesh_dir: Path
    vtk_dir: Path
    electrodes: Path
    physcardems_case: Path

    @classmethod
    def build(cls, dataset, case):
        ds = DATASETS[dataset]
        frame = get_ds_frame(str(REPO / ds.diastasis_csv), case)
        mesh_dir = Path(ds.output_root) / case
        candidates = [Path(ds.data_root) / case / "vtk-meshes", Path(ds.data_root) / case / case / "vtk-meshes"]
        vtk_dir = next((p for p in candidates if p.is_dir()), candidates[0])
        short = case[len(ds.case_prefix):] if case.startswith(ds.case_prefix) else case
        return cls(dataset=dataset, case=case, frame=frame, mesh_dir=mesh_dir, vtk_dir=vtk_dir,
                   electrodes=Path(ds.output_root) / f"{case}_electrodes_xyz.npy",
                   physcardems_case=PHYSCARDEMS / "cases" / ds.name / short)

    @property
    def mesh_xdmf(self):
        return self.mesh_dir / f"{self.case}_DS_frame{self.frame:03d}.xdmf"

    @property
    def boundary_tags(self):
        return self.mesh_dir / "boundary_tags"

    @property
    def model_inputs(self):
        return self.mesh_dir / "model_inputs"

    def tag(self, name):
        """A legacy-stage output in boundary_tags/."""
        return self.boundary_tags / f"{self.case}_frame{self.frame:03d}_{name}.npy"

    def model_input(self, name, ext="npy"):
        """A new-stage output in model_inputs/."""
        return self.model_inputs / f"{self.case}_frame{self.frame:03d}_{name}.{ext}"

    def surface(self, which):
        """biv-me surface: which = EPICARDIAL, LV_ENDOCARDIAL or RV_ENDOCARDIAL."""
        path = self.vtk_dir / f"{self.case}_{which}_{self.frame:03d}.vtk"
        assert path.exists(), f"missing biv-me surface {path}"
        return path


def case_parser(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS), help="dataset in config.py")
    ap.add_argument("--case", required=True, help="case ID, e.g. POP-HT_01-08")
    return ap


def read_input_mesh(paths):
    """TetGen mesh at the diastasis frame: points (mm) and tets, input ordering."""
    msh = meshio.read(paths.mesh_xdmf)
    return np.asarray(msh.points, dtype=float), np.asarray(msh.cells_dict["tetra"], dtype=np.int64)


def median_edge_length(P, T):
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    e = np.vstack([T[:, [i, j]] for i, j in pairs])
    return float(np.median(np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1)))


def load_rims(paths):
    rims = np.load(paths.model_input("valve_rims", "npz"))
    return {v: rims[v] for v in VALVES}