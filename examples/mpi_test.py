from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# ----------------------- Parameters -----------------------
N = 100                # matrix size (nao = nmo = N)
batch_size = 10        # tune for memory / performance

# ----------------------- Generate test data (only for verification) -----------------------
# In real code, load mat and vec from file
if rank == 0:
    mat = np.random.rand(N, N)
    vec = np.random.rand(N, N)   # C (nao, nmo)
else:
    mat = None
    vec = None

# Broadcast input data to all ranks (small enough for demo; in real case may read from shared file)
mat = comm.bcast(mat, root=0)
vec = comm.bcast(vec, root=0)

# ----------------------- Distribute output MO rows -----------------------
# Block distribution of MO rows (p-index)
mo_per_rank = N // size
extra = N % size

if rank < extra:
    mo_start = rank * (mo_per_rank + 1)
    local_mo = mo_per_rank + 1
else:
    mo_start = rank * mo_per_rank + extra
    local_mo = mo_per_rank

mo_end = mo_start + local_mo

print(f"Rank {rank}: owns MO rows {mo_start}:{mo_end} ({local_mo} rows)")

# ----------------------- Local output buffer -----------------------
local_mat_new = np.zeros((local_mo, N), dtype=np.float64)

# ----------------------- Parallel transformation -------------------
for ao_start in range(0, N, batch_size):
    ao_end = min(ao_start + batch_size, N)
    m_slab = mat[ao_start:ao_end, :]          # (batch_ao, N)

    for mo_batch_start in range(0, N, batch_size):
        mo_batch_end = min(mo_batch_start + batch_size, N)

        # Full c_slab for this AO and MO batch
        c_slab = vec[ao_start:ao_end, mo_batch_start:mo_batch_end]  # (batch_ao, batch_mo)

        # contrib has shape (batch_mo, N)
        contrib = np.einsum('ip,ij->pj', c_slab, m_slab, optimize=True)

        # Now: find overlap between this MO batch and our owned MO rows
        global_start = mo_batch_start
        global_end = mo_batch_end

        local_start = max(global_start, mo_start) - mo_start
        local_end = min(global_end, mo_end) - mo_start

        contrib_start = max(global_start, mo_start) - global_start
        contrib_end = min(global_end, mo_end) - global_start

        if local_start < local_end:  # there is overlap
            local_mat_new[local_start:local_end, :] += contrib[contrib_start:contrib_end, :]

# ----------------------- Gather to rank 0 -----------------------
if rank == 0:
    mat_new_full = np.empty((N, N), dtype=np.float64)
else:
    mat_new_full = None

# Number of rows per rank
row_counts = np.array([mo_per_rank + 1 if r < extra else mo_per_rank for r in range(size)])

# Number of elements (doubles) per rank: rows × columns
sendcounts = row_counts * N

# Displacements in the flat buffer (also in elements)
displs = np.cumsum(np.insert(sendcounts, 0, 0))[:-1]  # or manual loop

# Convert to Python lists or NumPy arrays MPI understands
sendcounts = tuple(sendcounts.tolist())
displs = tuple(displs.tolist())

# Now gather
comm.Gatherv(local_mat_new,  # sendbuffer: local (local_mo, N) array
             [mat_new_full, sendcounts, displs, MPI.DOUBLE],  # recvbuffer on root
             root=0)

# ----------------------- Verification (on rank 0) -----------------------
if rank == 0:
    # Serial reference
    mat_new_ref = np.einsum('ip,ij->pj', vec, mat, optimize=True)

    error = np.linalg.norm(mat_new_full - mat_new_ref)
    print(f"Parallel vs serial error: {error:.2e}")
    print("Success!" if error < 1e-10 else "Failure!")