from mpi4py import MPI
import numpy as np

def matvec(comm, A, x):
    m = A.shape[0]  # local rows
    p = comm.Get_size()
    xg = np.zeros(m * p, dtype='d')
    comm.Allgather([x, MPI.DOUBLE],
                   [xg, MPI.DOUBLE])
    y = np.dot(A, xg)
    return y

from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

print(f"Hello from rank {rank} of {size}")
# -------------------------------
# Global problem size
# -------------------------------
N = 8                   # global vector size
assert N % size == 0    # required by matvec
m = N // size           # rows per rank

# -------------------------------
# Build local matrix block A
# Each rank owns m rows of NxN matrix
# -------------------------------
A_local = np.zeros((m, N), dtype='d')
for i in range(m):
    global_row = rank * m + i
    A_local[i, :] = global_row + 1  # simple test pattern

# -------------------------------
# Build local vector block x
# Each rank owns m entries
# -------------------------------
x_local = np.arange(rank * m, (rank + 1) * m, dtype='d')

# -------------------------------
# Call matvec
# -------------------------------
y_local = matvec(comm, A_local, x_local)

# -------------------------------
# Print results
# -------------------------------
for r in range(size):
    comm.Barrier()
    if r == rank:
        print(f"Rank {rank}")
        print("A_local =\n", A_local)
        print("x_local =", x_local)
        print("y_local =", y_local)
        print("-" * 40)

