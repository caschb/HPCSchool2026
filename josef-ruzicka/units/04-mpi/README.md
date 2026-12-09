# MPI con Python: procesos que se envían mensajes

Lleva a la práctica las ideas de la presentación de memoria distribuida
(*Inter-node communication*) con [mpi4py](https://mpi4py.readthedocs.io).
Cada programa MPI se escribe en un archivo con `%%writefile` y se ejecuta
desde el cuaderno con `mpi.run("archivo.py", n=4)`, el equivalente de
`mpiexec -n 4 python archivo.py` en una terminal.

| | |
|---|---|
| Cuaderno | `lesson.ipynb` (en Colab: `colab/04-mpi.ipynb`, sin GPU) |
| Tiempo | 30 min |
| Hardware | solo CPU; idealmente 4 núcleos (Colab tiene 2: funciona, más lento) |
| Requisito | ninguno; la sección 4 retoma el ejemplo de autograd de `01-pytorch` |

## Secciones y ejercicios

| Sección | Ejercicio | Qué se completa |
|---|---|---|
| 1. Hola mundo | | (rank, size, SPMD) |
| 2. Mensajes punto a punto | 1 | un anillo con `sendrecv`: los vecinos con `%` |
| 3. Operaciones colectivas | 2 | π con un reparto cíclico y `reduce` |
| 4. De MPI a PyTorch | 3 | `Allreduce` de los gradientes (paralelismo de datos) |

## MPI en cada entorno

MPI viene de PyPI junto con mpi4py (lo instala la preparación del curso):
MPICH en Linux y macOS, Intel MPI en Windows. No hace falta cargar módulos
en Kabré. Si su entorno de Kabré se construyó antes de que existiera esta
lección, vuelva a ejecutar `bash jobs/kabre/setup-ondemand.sh` para
agregarlo.

Los archivos `.py` que crea el cuaderno quedan en esta carpeta; git los
ignora.
