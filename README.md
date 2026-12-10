# SSPD Active Learning

An interface between **stochastic saddle point dynamics (SSPD)** sampling and
[`remote_handler`](https://github.com/Madsen-s-research-group/remote_handler) that lets SSPD be used as the sampling
stage of an active learning (AL) loop running on remote HPC resources.

This package does not implement SSPD. It drives SSPD (via the `torch_SSPD` or
legacy `SSPD` packages) on a remote machine and hands the sampled structures
back to the rest of the AL loop (evaluation, training). The corresponding package implementing SSPD
can be found [`here`](https://github.com/Madsen-s-research-group/stochastic-saddle-point-dynamics/tree/remote_handler_paper).

## What it does

- Provides `SSPDSampler` (`sspd_al.run.sampler`), a subclass of
  `remote_handler.workflows.active_learning_base.Sampler` that can be passed to
  `StagedActiveLearningHandler`.
- Ships the cluster-side **payload scripts** (`src/sspd_al/run/scripts/`) that
  run SSPD on the target machine. They are copied to the remote machine, not
  imported, and are driven by an `input_sample.json` written by the sampler.
- Supports two backends:
  - **`torch_sim`** (`SSPD_torch_sim_sampling.py`): uses `torch_SSPD` with MACE
    models; trajectories are written as `SSPD_*.h5md` files.
  - **legacy** (`SSPD_sampling.py`): uses the JAX-based `SSPD` package; configs
    are written to `samples.xyz`.
- Targets different machines (GPU/CPU cluster, local) through `remote_handler`'s
  filesystem and cluster abstractions.
- Optionally reduces the sampled frames with a `remote_handler` **config
  selector** (`StrideSelector`, `QUESTSSelector`, `PipelineSelector`).

## Installation

```bash
pip install -e .
```

Core dependencies: `ase`, `numpy`, `remote_handler`. The backends run on the
remote machine and are optional extras:

```bash
pip install -e ".[torchsim]"   # torch_sim backend (torch_SSPD, torch_sim, h5py)
pip install -e ".[legacy]"     # legacy backend (SSPD, jax, h5py)
```

`torch_SSPD`, `SSPD` and `torch_sim` are local/private packages; install them
into the remote environment directly rather than from PyPI.

## How a sampling step works

1. `SSPDSampler.update(calcdir, sampler_input, **kwargs)` creates
   `calcdir/sample/results`, merges the default settings with `kwargs` and
   writes `input_sample.json`. It then builds a `SingleScriptTask` and copies
   the script, the input file, the start structure and the model file(s) to the
   remote machine.
   - `sampler_input` is the (single) model file from the trainer.
   - `kwargs["struct"]`, if given, overrides the start structure.
   - Any other `kwargs` (typically from a `Schedule.get_kwargs`) overwrite
     entries of `input_sample.json`.
2. `SSPDSampler.get_sampled_configs()` submits the job and polls until the
   payload writes the `is_finished.info` marker (otherwise `WorkflowError` is
   raised), collects `out/`, reads the trajectories, optionally applies the
   selector, and writes `out/samples.extxyz` (for the legacy backend without a
   selector, converted from `samples.xyz`). The path of that file is returned.

### `input_sample.json` keys

The two payloads read different keys; the sampler defaults
(`SSPDSampler._load_default_settings`) cover both, and `update(**kwargs)` / a
schedule overrides them (the `torch_sim` defaults are those of `run_SSPD_MACE`).

| Key | Used by | Meaning |
|---|---|---|
| `input_struct_path`, `model_file` | both | start structure / model (file names, relative to the job dir) |
| `N` | both | number of SSPD ensemble members |
| `seed` | both | random seed |
| `threshold` | both | resampling threshold |
| `inv_beta`, `max_acceptance`, `min_acceptance`, `initial_timestep`, `num_iterations`, `sampling_threshold`, `sampling_frequency`, `hessian_method` | legacy | SSPD step control and extraction frequency |
| `n_equil`, `n_sspd`, `n_anneal`, `n_relax`, `timestep`, `temp_sspd`, `temp_anneal`, `tilt_strength` | torch_sim | phase lengths, time step, temperatures, tilt strength |

## Quick start

A complete three-stage loop (SSPD sampling, ORCA evaluation, MACE training) is in
[`examples/paper_example3_Malondialdehyde_SSPD/run_al.py`](examples/paper_example3_Malondialdehyde_SSPD/run_al.py).
Cluster and job-template settings are in its `config/` folder, and `run_al.sh`
submits the driver as a Slurm job. The MACE-OFF23 foundation model is not
included; see `inputs/models/README.md`. Remote host aliases, paths and keys in
the example are placeholders to adapt to your setup.

```python
from remote_handler.core.cluster_handler import ClusterConfig
from remote_handler.core.file_handler import RemoteFileSystem
from sspd_al.run.sampler import SSPDSampler
from sspd_al.run.scripts import script_dir

gpu_fs = RemoteFileSystem(remote_alias="gpu_cluster", identityfile="~/.ssh/gpu_cluster_key")
cluster = ClusterConfig.from_file("config/servers/gpu_a100s.json")

sampler = SSPDSampler(
    remote_fs=gpu_fs,
    cluster_config=cluster,
    data_path="inputs/configs/malonaldehyde.xyz",
    sampling_script=script_dir() / "SSPD_torch_sim_sampling.py",
    torch_sim=True,
)
```

See [CONTEXT.md](CONTEXT.md) for a glossary of the terms used here.
