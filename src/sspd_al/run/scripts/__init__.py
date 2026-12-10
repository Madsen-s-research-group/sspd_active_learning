

from pathlib import Path

def script_dir() -> Path:
    """Return the directory holding the cluster-side SSPD payload scripts.

    The scripts (``SSPD_torch_sim_sampling.py``, ``SSPD_sampling.py``, ...) are
    shipped to the remote machine by ``SSPDSampler``; they are not imported.
    This is a function: call ``script_dir()`` to get the ``Path``.
    """
    return Path(__file__).resolve().parent