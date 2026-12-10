# CONTEXT.md

SSPD_active_learning adapts **stochastic saddle point dynamics (SSPD)** — as
implemented by the `torch_SSPD` package — into an active learning (AL) loop
that runs across different HPC resources. It is the layer that makes SSPD a
drop-in **sampler** for a `remote_handler`-orchestrated AL workflow.

## Glossary

**SSPD** — *stochastic saddle point dynamics*. A sampling method that explores
configuration space via saddle point transitions, implemented by the external
`torch_SSPD` package. This package does not implement SSPD; it *drives* it on a
remote machine.

**remote_handler** — the external package this one plugs into. It owns the HPC
abstraction (filesystems, cluster/scheduler config, remote job tasks) and the
active learning orchestration. `SSPDSampler` subclasses
`remote_handler.workflows.active_learning_base.Sampler`, so it is just one
actor in a larger AL loop. This package is the **interface between that loop
and SSPD**.

**Sampler** — the AL-loop actor that proposes candidate configurations for
evaluation. `SSPDSampler` is this package's sampler: it packages an SSPD run as
a remote task, submits it, and collects the resulting candidate configurations.

**sampling script / payload (CLI)** — the cluster-side *payload*: the
plain-Python script (one of `SSPD_torch_sim_sampling.py` / `SSPD_sampling.py`)
that actually runs SSPD on the target machine. It is driven by the
`input_sample.json` produced by the sampler.

**remote filesystem (`remote_fs`)** — `FileSystemHandlerBase` abstraction for the
machine on which sampling runs (GPU/CPU cluster, local, etc.). Lets the same
sampler target different HPC resources without change.

**cluster config (`cluster_config`)** — scheduler/resource description (queue,
partition, cores, submit template) for a specific machine, from
`remote_handler.core.cluster_handler.ClusterConfig`.

**single-script task** — the remote job unit: a sampling task executed by
submitting one script and polling until a success marker (`is_finished.info`)
appears. Bundles the script, input, model files, and structure onto the remote
machine.

**sampling script input (`input_sample.json`)** — the parameter bundle driving a
sampling run (`threshold`, `inv_beta`, `N`, timestep, iterations, model file,
seed, …). Written by the sampler; consumed by the payload.

**config selector** — optional post-processing that reduces the sampled
trajectories to the candidate set actually sent on for evaluation
(`PipelineSelector`/`StrideSelector`/`QUESTSSelector`), writing `samples.extxyz`.

**Active learning loop** — the cycle
*sampling → evaluation → training → sampling → …* orchestrated by
`remote_handler` (`StagedActiveLearningHandler`). This package contributes the
*sampling* stage; the evaluator (e.g. DFT) and trainer (e.g. MACE) come from
`remote_handler`.

**candidate configuration** — a structure produced by SSPD sampling and emitted
(as `samples.extxyz`) for the evaluator to score. The currency the sampler
passes to the rest of the AL loop.

## Conventions

- Sampling payloads live in this repo under `src/sspd_al/run/scripts/`; they are
  shipped to the remote machine, not imported.
- `SSPDSampler` supports two backends: `torch_sim` (h5md trajectories) and the
  legacy non-torch backend (`*.xyz` trajectories).
- A successful run is signalled by an `is_finished.info` marker written by the
  payload and polled by the task.

_Empty until ADRs are written: `docs/adr/`._
