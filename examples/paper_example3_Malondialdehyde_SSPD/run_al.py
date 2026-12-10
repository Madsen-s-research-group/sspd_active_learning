"""
Active learning workflow for malonaldehyde using SSPD sampling.

Three-stage loop, orchestrated by remote_handler's StagedActiveLearningHandler:
  1. Sampling:   SSPDSampler runs stochastic saddle point dynamics (torch_SSPD +
                 MACE) on the GPU cluster (gpu_cluster, A100) starting from the
                 initial structure; the sampled frames are reduced by a selector
                 (stride, then QUESTS) to NUM_SAMPLE candidate configurations.
  2. Evaluation: ORCAEvaluator computes reference energies and forces
                 (wB97M-V/def2-TZVPD) for the candidates on the CPU cluster.
  3. Training:   MaceModelTrainer finetunes the MACE model (LoRA template) on
                 the accumulated database on the GPU cluster (gpu_cluster, A40).

The cycle sampling -> evaluation -> training -> sampling -> ... is repeated for
`num_iterations` iterations, starting from the MACE-OFF23 foundation model. The
SSPD temperature rises by a fixed step each iteration (see SamplerSchedule).

Usage:
    Adjust the paths, hosts and parameters below to your setup, then run:
        python run_al.py        (or submit with run_al.sh)
"""

import os

# Ensure writable TMPDIR (Slurm nodes may restrict /tmp)
_tmpdir = os.path.expanduser("~/tmp")
os.makedirs(_tmpdir, exist_ok=True)
os.environ["TMPDIR"] = _tmpdir

import logging
import sys
from pathlib import Path

import ase.io
import ase.units

from remote_handler.core.cluster_handler import ClusterConfig
from remote_handler.core.file_handler import RemoteFileSystem, LocalFileSystem
from remote_handler.scripts import input_models
from remote_handler.workflows.evaluators import ORCAEvaluator
from remote_handler.workflows.staged_active_learning import StagedActiveLearningHandler
from remote_handler.workflows.trainers import MaceModelTrainer
from remote_handler.workflows import active_learning_base
from remote_handler.workflows.selectors import PipelineSelector, QUESTSSelector, StrideSelector

from sspd_al.run.sampler import SSPDSampler
from sspd_al.run.scripts import script_dir

logging.basicConfig(level=logging.INFO, stream=sys.stdout)

# ---------------------------------------------------------------------------
# Paths  (adjust to your setup)
# ---------------------------------------------------------------------------
calchome = Path(__file__).parent.resolve()
rh_scripts_dir = Path(input_models.__file__).parent
sspd_scripts_dir = script_dir()
cluster_config_dir = calchome / "config" / "servers"
template_dir = calchome / "config" / "templates"
inputs_dir = calchome / "inputs"
inputs_dir.mkdir(parents=True, exist_ok=True)

# Cluster filesystems
gpu_fs = RemoteFileSystem(
    remote_alias="gpu_cluster",
    local_temp_path=_tmpdir,
    identityfile="~/.ssh/gpu_cluster_key",
)  # GPU cluster for sampling + training

dft_fs = LocalFileSystem()  # CPU cluster for DFT

# Working directories on the respective machines (adjust)
EVALUATOR_DIR = "/path/to/remote/workdir/eval_dir"
TRAIN_DIR = "/path/to/remote/workdir/train_dir"
SAMPLING_DIR = "/path/to/remote/workdir/sample_dir"
MACE_TRAIN_SCRIPT = "mace_run_train" 

# number of structures to sample each iteration
NUM_SAMPLE = 20

# number of SSPD ensemble members (N)
NUM_ENSEMBLE = 100

# number of AL iterations
num_iterations = 10

gpu_cluster_config_a100s = ClusterConfig.from_file(
    cluster_config_dir / "gpu_a100s.json"
)
gpu_cluster_config_a100s.savepath = SAMPLING_DIR

gpu_cluster_config_a40 = ClusterConfig.from_file(
    cluster_config_dir / "gpu_a40.json"
)
gpu_cluster_config_a40.savepath = TRAIN_DIR

dft_cluster_config = ClusterConfig.from_file(cluster_config_dir / "cpu_dft.json")
dft_cluster_config.savepath = EVALUATOR_DIR


# ---------------------------------------------------------------------------
# Inputs  (adjust to your system)
# ---------------------------------------------------------------------------
mace_template = template_dir / "mace_lora.yaml.template"
foundation_model = calchome / "inputs" / "models" / "MACE-OFF23_medium.model"
initial_config = calchome / "inputs" / "configs" / "malonaldehyde.xyz"

# ---------------------------------------------------------------------------
# 1. Sampler: SSPD Sampler
# ---------------------------------------------------------------------------

selector = PipelineSelector(
    [
        StrideSelector(n_configs=1000),
        QUESTSSelector(n_configs=NUM_SAMPLE, method="msc"),
    ]
)



SSPD_sampler = SSPDSampler(
    remote_fs=gpu_fs,
    cluster_config=gpu_cluster_config_a100s,
    data_path=initial_config,
    sampling_script=sspd_scripts_dir / "SSPD_torch_sim_sampling.py",
    remote_savepath=Path(SAMPLING_DIR),
    loop_time=30,
    torch_sim=True,
)

# ---------------------------------------------------------------------------
# 2. Evaluator: ORCAEvaluator
# ---------------------------------------------------------------------------

orca_evaluator = ORCAEvaluator(
    singlepoint_script=rh_scripts_dir / "orca_singlepoint.py",
    remote_fs=dft_fs,
    cluster_config=dft_cluster_config,
    num_parallel=10,
    remote_savepath=Path(EVALUATOR_DIR),
    n_processors=1,
    loop_time=30,
    required_fraction=0.9,
    orcasimpleinput="wB97M-V def2-TZVPD RIJCOSX def2/J",
)


# ---------------------------------------------------------------------------
# 3. Trainer: MaceModelTrainer
# ---------------------------------------------------------------------------

mace_trainer = MaceModelTrainer(
    remote_fs=gpu_fs,
    cluster_config=gpu_cluster_config_a40,
    training_script=rh_scripts_dir / "mace" / "mace_training.py",
    config_file=mace_template,
    remote_savepath=Path(TRAIN_DIR),
    remote_mace_train_runner=MACE_TRAIN_SCRIPT,
    loop_time=30,
    num_models=1,
)


# ---------------------------------------------------------------------------
# Active Learning Loop
# ---------------------------------------------------------------------------



class SamplerSchedule(active_learning_base.Schedule):

    def __init__(
        self, num_iterations: int, starting_temperature: float, temperature_step: float
    ):
        self.temperature = starting_temperature
        self.temperature_step = temperature_step
        super().__init__(num_iterations)

    def get_kwargs(self, iteration_idx):
        temperature = self.temperature + self.temperature_step * iteration_idx
        # Keys are written to input_sample.json and read by the torch_sim payload
        # (see SSPD_torch_sim_sampling.py).
        kwargs = {
            "threshold": 0.975,
            "n_equil": 500,
            "n_sspd": 3000,
            "n_anneal": 5000,
            "n_relax": 5000,
            "N": NUM_ENSEMBLE,
            "timestep": 0.025,
            "temp_sspd": temperature,
            "temp_anneal": 400,
            "tilt_strength": 2.5,
            "sampling_frequency": 5,
        }
        return kwargs


sampler_schedule = SamplerSchedule(num_iterations, 500, 100)


al_handler = StagedActiveLearningHandler.from_actors(
    sampler=SSPD_sampler,
    evaluator=orca_evaluator,
    trainer=mace_trainer,
    calchome=calchome,
    selector=selector,
    selector_reference_from="evaluator",
    initial_selector_reference=None,
    sampler_schedule=sampler_schedule,
    num_iterations=num_iterations,
    cycle_entry_point="sampler",
    cycle_exit_point="training",
    initial_sampler_out=None,
    initial_evaluator_out=None,
    initial_trainer_out=foundation_model,
    combine_evaluator_outputs=True,
    sampler_output_extension="extxyz",
    trainer_output_extension="model",
)

al_handler.run()
