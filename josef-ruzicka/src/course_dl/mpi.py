"""Launch small MPI programs from a notebook, for the lesson 04-mpi.

A Jupyter kernel is one process, and an MPI program is several processes that
start together. So the lesson writes each program to a file (``%%writefile``)
and runs it with :func:`run`, which is what ``mpiexec -n 4 python file.py``
does in a terminal: it prints that command, runs it, and shows its output.

The MPI library comes from PyPI with mpi4py: MPICH on Linux and macOS (the
``mpich`` wheel), Intel MPI on Windows (``impi-rt``). Both install ``mpiexec``
next to the Python of the environment, which is where :func:`mpiexec` looks
first. MPICH, unlike Open MPI, runs as root (Google Colab) and with more
processes than cores (Colab has 2) without extra options.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import sys
import uuid
from pathlib import Path


class MPIError(Exception):
    """The MPI program failed, hung, or MPI is not installed; the message says what to do."""


def mpiexec() -> str:
    """The ``mpiexec`` of this environment, else the first one on the PATH."""
    __tracebackhide__ = True
    python = Path(sys.executable)
    names = ("mpiexec.exe",) if os.name == "nt" else ("mpiexec", "mpirun")
    folders = (
        python.parent,
        python.parent.parent / "Library" / "bin",
        python.parent.parent / "bin",
    )
    for folder in folders:
        for name in names:
            if (folder / name).is_file():
                return str(folder / name)
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    raise MPIError(
        "no se encontró `mpiexec`. Instale MPI en este entorno de Python con\n"
        "   pip install mpi4py mpich      (Linux y macOS)\n"
        "   pip install mpi4py impi-rt    (Windows)\n"
        "En Kabré y en Colab, la preparación del curso ya lo instala."
    ) from None


def command(script: str | Path, n: int, tag: str = "") -> list[str]:
    """The command line that runs ``script`` with ``n`` MPI processes.

    ``tag`` goes into every process's command line as ``python -X course-mpi=<tag>``
    (Python accepts and ignores unknown ``-X`` options), so that the processes of
    one run can be found and stopped.
    """
    cmd = [mpiexec(), "-n", str(n)]
    if sys.platform.startswith("linux"):
        # Start every process on this machine, even inside a Slurm job (Kabré):
        # without it, MPICH would launch them through Slurm.
        cmd[1:1] = ["-launcher", "fork"]
    python = [sys.executable, "-X", f"course-mpi={tag}"] if tag else [sys.executable]
    return [*cmd, *python, str(script)]


def _stop(process: subprocess.Popen, tag: str) -> None:
    """Stop ``mpiexec`` and every process of its run."""
    if os.name != "nt":
        # MPICH starts the ranks as descendants of mpiexec, in its session.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        return
    # Intel MPI on Windows starts the ranks through a helper that exits, so they
    # are not descendants of mpiexec: find them by the tag in their command line.
    # They and their parent, the hydra_pmi_proxy that holds the output pipe, are stopped.
    find = (
        "$all = Get-CimInstance Win32_Process; "
        "$run = $all | Where-Object { $_.ProcessId -ne $PID -and "
        f"$_.CommandLine -like '*course-mpi={tag}*' }}; "
        "$proxies = $all | Where-Object { $_.Name -eq 'hydra_pmi_proxy.exe' -and "
        "$run.ParentProcessId -contains $_.ProcessId }; "
        "@($run) + @($proxies) | ForEach-Object { "
        "Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", find], capture_output=True, timeout=60)
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)


def _environment(**extra: str) -> dict[str, str]:
    """This process's environment without a parent launcher's PMI variables.

    Inside an ``srun`` step, Slurm sets PMI_* / PMIX_* for its own tasks; a
    process started from there would try to join that job and fail in MPI_Init.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PMI_", "PMIX_"))}
    env.update(extra)
    return env


def run(script: str | Path, n: int = 4, *, timeout: float = 60, show: bool = True) -> str:
    """Run ``script`` with ``n`` MPI processes and return what they printed.

    With ``show``, it first prints the equivalent terminal command and then the
    output. If the program does not finish in ``timeout`` seconds (for example,
    two processes that wait for each other), every process is stopped.
    """
    __tracebackhide__ = True
    script = Path(script)
    if not script.is_file():
        raise MPIError(
            f"no existe el archivo {script}: ejecute antes la celda %%writefile que lo crea."
        )
    tag = uuid.uuid4().hex[:12]
    if show:
        print(f"$ mpiexec -n {n} python {script}")
    process = subprocess.Popen(
        command(script, n, tag),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_environment(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"),
        start_new_session=os.name != "nt",
    )
    try:
        output, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _stop(process, tag)
        try:
            output, _ = process.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            output = ""
        if show and output:
            print(output, end="")
        raise MPIError(
            f"el programa no terminó en {timeout:.0f} s y se detuvo. Si un proceso espera un mensaje "
            "que nadie le envía (o dos procesos se esperan el uno al otro), se queda bloqueado "
            "para siempre: revise quién envía y quién recibe."
        ) from None
    if show:
        print(output, end="")
    if process.returncode != 0:
        raise MPIError(
            f"el programa terminó con error (código {process.returncode}): lea la salida de arriba."
        )
    return output


def library() -> str:
    """The first line of the MPI library's version string, from a one-process run."""
    probe = "from mpi4py import MPI; print(MPI.Get_library_version().splitlines()[0].strip())"
    done = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=60,
        env=_environment(),
    )
    if done.returncode != 0:
        raise MPIError("mpi4py no funciona en este entorno:\n" + done.stderr[-1500:])
    return done.stdout.strip()
