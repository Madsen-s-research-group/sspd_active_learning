"""
SSPD sampler for ``remote_handler`` active learning workflows.

``SSPDSampler`` packages an SSPD run as a remote job (``SingleScriptTask``),
submits it, and returns the sampled candidate configurations as a
``samples.extxyz`` file for the evaluator stage of the AL loop.
"""

import json
import logging
import os
from pathlib import Path
from typing import Optional

import ase.io
import numpy as np
from ase import Atoms

from remote_handler.core.cluster_handler import ClusterConfig
from remote_handler.core.file_handler import FileSystemHandlerBase
from remote_handler.core.tasks import SingleScriptTask
from remote_handler.exceptions import WorkflowError
from remote_handler.workflows.selectors import ConfigSelector
from remote_handler.workflows.active_learning_base import Sampler

from sspd_al.run.scripts import script_dir
logger = logging.getLogger(__name__)


_SCRIPTS_DIR = script_dir()

class SSPDSampler(Sampler):
    """Sampler that runs stochastic saddle point dynamics on a remote machine.

    Lifecycle (called by the AL handler each iteration):
      1. ``update``: write ``input_sample.json`` and stage script, structure
         and model file(s) on the remote machine.
      2. ``get_sampled_configs``: submit, wait for ``is_finished.info``,
         collect results, read trajectories, optionally apply the selector and
         return the path of ``samples.extxyz``.
    """

    def __init__(
        self,
        remote_fs: FileSystemHandlerBase,
        data_path: os.PathLike,  # local path to the starting structure (e.g. .xyz)
        cluster_config: ClusterConfig,
        sampling_script: Optional[os.PathLike] = None,
        remote_savepath: Optional[os.PathLike] = None,
        loop_time: float = 30,
        selector: Optional[ConfigSelector] = None,
        torch_sim: bool = False,
    ):
        """
        Args:
            remote_fs: ``FileSystemHandlerBase`` for the machine on which the
                sampling is run.
            data_path: Starting structure; copied to the remote machine. A
                ``struct`` kwarg passed to ``update`` overrides it.
            cluster_config: Scheduler/resource description of the machine.
            sampling_script: Remote payload script. If ``None``, falls back to
                ``SSPD_torch_sim_sampling.py`` (``torch_sim=True``) or
                ``SSPD_sampling.py`` from ``sspd_al.run.scripts``.
            remote_savepath: Directory on the remote machine in which the job
                files are stored.
            loop_time: Interval (seconds) at which to poll whether the
                sampling job has finished.
            selector: Optional ``ConfigSelector`` that reduces the sampled
                frames to the candidate set written to ``samples.extxyz``.
            torch_sim: Use the ``torch_sim`` backend (h5md trajectories)
                instead of the legacy backend (``*.xyz`` trajectories).
        """
        super().__init__()
        if sampling_script is None:
            sampling_script = (
                _SCRIPTS_DIR
                / (
                    "SSPD_torch_sim_sampling.py"
                    if torch_sim
                    else "SSPD_sampling.py"
                )
            )
        self.remote_fs = remote_fs
        self.sampling_script = sampling_script
        self.data_path = data_path
        self.remote_savepath = remote_savepath
        self.loop_time = loop_time
        self.cluster_config = cluster_config
        self.selector = selector
        self.torch_sim = torch_sim
    
    def _load_default_settings(self):
        """Default ``input_sample.json`` content for both backends.

        Contains the legacy-backend keys plus the ``torch_sim``-backend keys
        (defaults of ``run_SSPD_MACE``); each payload reads only its own.
        Requires ``self.model_files`` (set in ``update``).
        """
        script_input = {
            "input_struct_path": self.data_path,
            "threshold": 0.99,
            "inv_beta": 0.05,
            "max_acceptance": 1.0,
            "min_acceptance": 0.5,
            "initial_timestep": 0.01,
            "num_iterations": 10000,
            "sampling_threshold": 0,
            "sampling_frequency": 50,
            "N": 100,
            "model_file": self.model_files.name,
            "seed": np.random.randint(1e6),
            "num_iterations_OL": None,
            "hessian_method": "hessian",
            # torch_sim backend (defaults of torch_SSPD's run_SSPD_MACE)
            "n_equil": 1000,
            "n_sspd": 5000,
            "n_anneal": 5000,
            "n_relax": 5000,
            "timestep": 0.01,
            "temp_sspd": 2000,
            "temp_anneal": 400,
            "tilt_strength": 1.0,
        }
        return script_input
    


    def update(
        self, calcdir: Path, sampler_input: list[Path], **kwargs
    ) -> None:
        """Prepare the sampling job and stage its files on the remote machine.

        Args:
            calcdir: Local directory of the current AL iteration; ``sample/``
                and ``sample/results/`` are created inside it.
            sampler_input: Model file (from the trainer) used by SSPD; a
                one-element list is accepted.
            **kwargs: Overrides for ``input_sample.json`` entries (usually from
                a ``Schedule``). ``struct`` additionally replaces the starting
                structure. ``Path`` values are reduced to their file name,
                since files are copied flat into the remote job directory.
        """
        self.sample_dir = calcdir / "sample"
        self.results_dir = self.sample_dir / "results"
        os.makedirs(self.sample_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)

        # The payloads use a single model; accept a one-element list as well.
        if isinstance(sampler_input, (list, tuple)):
            if len(sampler_input) != 1:
                raise ValueError(
                    "SSPDSampler supports exactly one model file, got "
                    f"{len(sampler_input)}."
                )
            sampler_input = sampler_input[0]
        self.model_files = Path(sampler_input)

        if "struct" in kwargs.keys():
            self.data_path = kwargs["struct"]
        # A Path is required so that only its file name ends up in the JSON.
        self.data_path = Path(self.data_path)
        script_input = self._load_default_settings()
        for key in kwargs.keys():
            script_input[key] = kwargs[key]
        for key in script_input.keys():
            if isinstance(script_input[key], Path):
                script_input[key] = str(script_input[key].name)
        self.script_input_file = (
            self.results_dir / "input_sample.json"
        )  # script input file
        with open(self.script_input_file, "w") as f:
            f.write(json.dumps(script_input))

        self.sampling_task = SingleScriptTask(
            local_savepath=self.results_dir,
            input_file=self.script_input_file,
            cluster_config=self.cluster_config,
            remote_fs=self.remote_fs,
            script_file=self.sampling_script,
            remote_savepath=self.remote_savepath,
            jobfile_name="run_sample.sh",
            jobname="sample",
            logfile="sample.log",
            n_processors=1,
            loop_time=self.loop_time,
            collect_only=False,
        )

        self.sampling_task.allocate_data()  # moves script and input files

        self.sampling_task.copy_file(self.data_path)
        self.sampling_task.copy_file(self.model_files)

    def get_sampled_configs(self) -> Path:
        """Run the sampling job and return the path of ``samples.extxyz``.

        Raises:
            WorkflowError: if the job did not write ``is_finished.info``.

        Without a selector, the legacy payload's ``out/samples.xyz`` is
        converted to ``out/samples.extxyz``.
        """
        self.sampling_task.submit()
        if not self.sampling_task.finish_check():
            raise WorkflowError(
                "SSPD sampling did not finish successfully "
                "(no is_finished.info marker). Check the job logs in "
                f"{self.sampling_task.calcdir}."
            )
        self.sampling_task.collect_results()
        # TODO: separate the trajectory "reader" functions per backend, or drop
        # support for the legacy (non torch-sim) backend.
        results_path = Path(self.sampling_task.local_savepath) / "out"
        if self.torch_sim:
            # Read the h5md trajectories (SSPD_*.h5md, one per ensemble member
            # and stage). Writing extxyz in the payload is possible, but h5md
            # is preferred.
            torch_sim_alist = []
            from torch_sim.trajectory import TorchSimTrajectory

            traj_paths = sorted(results_path.glob("SSPD_*.h5md"))
            for tp in traj_paths:
                with TorchSimTrajectory(tp) as traj:
                    for i in range(len(traj)):
                        atoms = traj.get_atoms(frame=i)
                        atoms.cell.array = atoms.cell.array.T
                        torch_sim_alist.append(atoms)

        if self.selector is not None:
            # The selector takes a list of trajectories (each a list of Atoms).
            grouped_frames = None
            if not self.torch_sim:
                # legacy backend: one group per *.xyz trajectory file
                traj_paths = sorted(results_path.glob("*.xyz"))
                if traj_paths:
                    grouped_frames: list[list[Atoms]] = []
                    for traj_path in traj_paths:
                        traj = ase.io.read(str(traj_path), index=":")
                        grouped_frames.append(traj)

            else:
                # torch_sim backend: all h5md frames form a single group
                grouped_frames = [torch_sim_alist]
            if grouped_frames:
                selected = self.selector.select(grouped_frames)
                os.makedirs(results_path, exist_ok=True)
                output_path = results_path / "samples.extxyz"
                ase.io.write(output_path, selected)
            else:
                raise WorkflowError(
                    f"No output trajectory files found in {results_path}."
                )

        else:
            output_path = results_path / "samples.extxyz"
            if self.torch_sim:
                ase.io.write(output_path, torch_sim_alist)
            else:
                # legacy payload writes samples.xyz (extxyz format)
                ase.io.write(
                    output_path,
                    ase.io.read(str(results_path / "samples.xyz"), index=":"),
                )

        logger.info(f"SSPD sampled configurations written to {output_path}")
        return output_path
