"""
Cluster-side payload: SSPD sampling with ``torch_SSPD`` (torch_sim) and MACE.

Run on the remote machine as ``python SSPD_torch_sim_sampling.py input_sample.json``.
Reads the run parameters from the JSON file (written by ``SSPDSampler``) and
calls ``run_SSPD_MACE`` from ``torch_SSPD.runners.MACE_runners``, which runs SSPD in
four phases (equilibration ``n_equil``, SSPD ``n_sspd``, annealing
``n_anneal``, relaxation ``n_relax``) and writes ``SSPD_*.h5md`` trajectories
to ``<jobdir>/out`` (created here). Finally writes the
``is_finished.info`` marker that the host polls for.
"""

import json
import os
import sys
from pathlib import Path

import ase.units
from torch_SSPD.runners.MACE_runners import run_SSPD_MACE


def main():
    # argv[1]: path to input_sample.json; the job directory is its parent.
    spath = Path(sys.argv[1])
    calcpath = Path(spath).parent
    INPUTFILE = Path(spath)
    input_args = json.load(open(INPUTFILE, "r"))

    model_path = calcpath / input_args["model_file"]
    input_struct_path = calcpath / input_args["input_struct_path"]

    # run_SSPD_MACE requires the output directory to exist
    out_dir = calcpath / "out"
    os.makedirs(out_dir, exist_ok=True)

    sspd_kwargs = dict(
        model_file=model_path,
        n_equil=input_args["n_equil"],
        n_sspd=input_args["n_sspd"],
        n_anneal=input_args["n_anneal"],
        n_relax=input_args["n_relax"],
        dt=input_args["timestep"],
        N=input_args["N"],
        seed=input_args["seed"],
        resampling_threshold=input_args["threshold"],
        n_traj_out=1,
        temp_sspd=input_args["temp_sspd"],
        temp_anneal=input_args["temp_anneal"],
        tilt_strength=input_args["tilt_strength"],
        out_path_dir=out_dir,
    )

    run_SSPD_MACE(input_struct_path, **sspd_kwargs)


    # Success marker checked by SingleScriptTask.finish_check on the host.
    (calcpath / "is_finished.info").write_text(
        "SSPD torch_sim sampling finished"
    )


if __name__ == "__main__":
    main()
