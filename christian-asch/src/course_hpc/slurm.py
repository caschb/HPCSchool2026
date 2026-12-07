"""Submit batch jobs safely from inside another job (for example a Jupyter kernel).

``sbatch`` forwards the submitter's ``SLURM_*`` variables to the new job even
with ``--export=NONE``. Inside an OnDemand Jupyter job those describe the
*notebook's* allocation; on Kabré GPU partitions they include
``SLURM_MEM_PER_CPU``, which breaks multi-node ``mpirun`` in the submitted job.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence


def clean_environment(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    environ = os.environ if environ is None else environ
    return {k: v for k, v in environ.items() if not k.startswith("SLURM_")}


def submit(args: Sequence[str], *, check: bool = True) -> str:
    """Run ``sbatch --parsable <args>`` without inherited Slurm variables; return the job id."""
    result = subprocess.run(
        ["sbatch", "--parsable", *args],
        env=clean_environment(),
        capture_output=True,
        text=True,
        check=check,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip())
    return result.stdout.strip().split(";")[0]
