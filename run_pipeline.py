"""Run the model-input stages and the physcardems export for one or more cases.

    python run_pipeline.py --dataset popht --cases POP-HT_01-08
    python run_pipeline.py --dataset popht --cases all
    python run_pipeline.py --dataset popht --cases POP-HT_01-08 --from activation --force

Runs from any environment: each stage is started with `conda run` in the environment
listed in STAGES. A stage is skipped when its outputs exist, unless --force is given
(--force applies to the stages selected with --from / --to).
Prerequisites per case, from the earlier manual stages: diastasis frame in the dataset's CSV,
TetGen mesh, boundary_tags/ (ab, tm_ep, rvlv) and the electrodes. Cases without them are skipped.
Each case's output is also written to model_inputs/<case>_pipeline.log.
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

from config import DATASETS, REPO
from pipeline_common import CasePaths

DOLFINX_ENV = "cardiac_mesh_dolfinx"
STAGES = [  # (script, conda environment, outputs)
    ("surface_regions", DOLFINX_ENV, lambda p: [p.model_input("boundary_faces"), p.model_input("valve_rims", "npz"),
                                                p.model_input("tissue")]),
    ("fibres_ldrb", DOLFINX_ENV, lambda p: [p.model_input(k) for k in ("f0", "s0", "n0")]),
    ("activation", DOLFINX_ENV, lambda p: [p.model_input("lat_ms"), p.model_input("celltype")]),
    ("export_physcardems", DOLFINX_ENV, lambda p: [p.physcardems_case / "case.toml"]),
]
STAGE_NAMES = [s[0] for s in STAGES]


def conda_executable():
    exe = os.environ.get("CONDA_EXE") or shutil.which("conda") or str(Path.home() / "miniconda3/bin/conda")
    assert Path(exe).exists(), "conda not found: set CONDA_EXE or put conda on PATH"
    return exe


def all_cases(dataset):
    ds = DATASETS[dataset]
    with open(REPO / ds.diastasis_csv) as f:
        return [row["case_id"] for row in csv.DictReader(f) if row.get("ds_frame") not in (None, "", "None")]


def missing_prerequisites(paths):
    needed = [paths.mesh_xdmf, paths.tag("ab"), paths.tag("tm_ep"), paths.tag("rvlv"), paths.electrodes]
    return [str(p) for p in needed if not p.exists()]


def run_stage(conda, env, script, args, log):
    cmd = [conda, "run", "--no-capture-output", "-n", env, "python", f"{script}.py", *args]
    proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        sys.stdout.write(line)
        log.write(line)
    return proc.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--cases", nargs="+", required=True, help="case IDs, or 'all'")
    ap.add_argument("--from", dest="first", choices=STAGE_NAMES, default=STAGE_NAMES[0])
    ap.add_argument("--to", dest="last", choices=STAGE_NAMES, default=STAGE_NAMES[-1])
    ap.add_argument("--force", action="store_true", help="rerun selected stages even if their outputs exist")
    ap.add_argument("--activation", choices=("reference", "uniform"), default="reference",
                    help="method for the activation stage")
    args = ap.parse_args()

    conda = conda_executable()
    stages = STAGES[STAGE_NAMES.index(args.first): STAGE_NAMES.index(args.last) + 1]
    cases = all_cases(args.dataset) if args.cases == ["all"] else args.cases
    summary = {}
    for case in cases:
        print(f"\n{'=' * 70}\n{case}")
        try:
            paths = CasePaths.build(args.dataset, case)
        except Exception as e:
            summary[case] = f"skipped: {e}"
            print(f"  {summary[case]}")
            continue
        missing = missing_prerequisites(paths)
        if missing:
            summary[case] = "skipped: missing " + ", ".join(Path(m).name for m in missing)
            print(f"  {summary[case]}")
            continue
        paths.model_inputs.mkdir(parents=True, exist_ok=True)
        status = "done"
        rerun = args.force      # once a stage runs, every later stage reruns too
        with open(paths.model_inputs / f"{case}_pipeline.log", "a") as log:
            for script, env, outputs in stages:
                if not rerun and all(p.exists() for p in outputs(paths)):
                    print(f"--- {script}: outputs exist, skipped")
                    continue
                rerun = True
                print(f"--- {script} ({env})")
                log.write(f"\n--- {script}\n")
                extra = ["--method", args.activation] if script == "activation" else []
                code = run_stage(conda, env, script, ["--dataset", args.dataset, "--case", case, *extra], log)
                if code != 0:
                    status = f"failed at {script} (exit {code})"
                    break
        summary[case] = status

    print(f"\n{'=' * 70}\nsummary:")
    for case, status in summary.items():
        print(f"  {case}: {status}")


if __name__ == "__main__":
    main()