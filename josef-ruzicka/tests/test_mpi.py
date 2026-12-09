"""The MPI launcher of 04-mpi runs a program, stops a hung one, and its checks read the output."""

import pytest

from course_dl import exercises
from course_dl.exercises import ExerciseNotDone

pytest.importorskip("mpi4py")
mpi = pytest.importorskip("course_dl.mpi")

try:
    mpi.mpiexec()
except mpi.MPIError:
    pytest.skip("no mpiexec in this environment", allow_module_level=True)

HELLO = """
from mpi4py import MPI
print(f"rank {MPI.COMM_WORLD.Get_rank()} of {MPI.COMM_WORLD.Get_size()}")
"""

DEADLOCK = """
from mpi4py import MPI
comm = MPI.COMM_WORLD
comm.recv(source=1 - comm.Get_rank())
"""

RING = """
from mpi4py import MPI
comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
right = {right}
left = (rank - 1) % size
received = comm.sendrecv(rank, dest=right, source=left)
print(f"proceso {{rank}}: recibí {{received}} del proceso {{left}}")
"""


@pytest.mark.slow
def test_run_starts_every_process(tmp_path):
    script = tmp_path / "hello.py"
    script.write_text(HELLO, encoding="utf-8")
    output = mpi.run(script, n=3, show=False)
    assert sorted(line for line in output.splitlines() if line.startswith("rank")) == [
        "rank 0 of 3",
        "rank 1 of 3",
        "rank 2 of 3",
    ]


@pytest.mark.slow
def test_a_hung_program_is_stopped(tmp_path):
    script = tmp_path / "deadlock.py"
    script.write_text(DEADLOCK, encoding="utf-8")
    with pytest.raises(mpi.MPIError, match="no terminó"):
        mpi.run(script, n=2, timeout=5, show=False)


@pytest.mark.slow
def test_ring_check(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "anillo.py").write_text(RING.format(right="(rank + 1) % size"), encoding="utf-8")
    exercises.check_mpi_ring("anillo.py")
    (tmp_path / "anillo.py").write_text(RING.format(right="...  # TODO 1a: x"), encoding="utf-8")
    with pytest.raises(ExerciseNotDone, match="sin reemplazar"):
        exercises.check_mpi_ring("anillo.py")
