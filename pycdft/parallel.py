from mpi4py import MPI
import h5py
import numpy as np
import time

def ao2mo_mpi(erifile, mocoef_a, mocoef_b, stype, memory_limit):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    batch_pq = 20
    batch_ao = 20

    chkf = h5py.File(erifile, 'a', driver="mpio", comm=comm)

    assert mocoef_a.shape == mocoef_b.shape
    nao, nmo = mocoef_a.shape

    ijkl = chkf["eri"]
    pqrs = chkf[f'pqrs_{stype}']

    t0 = time.time()
    pq_blocks = [(p0, q0) for p0 in range(0, nmo, batch_pq) for q0 in range(0, nmo, batch_pq)]
    for idx, (p0, q0) in enumerate(pq_blocks):
        if idx % size != rank:
            continue
        p1 = min(p0 + batch_pq, nmo)
        q1 = min(q0 + batch_pq, nmo)
        pqrs_block = np.zeros((p1 - p0, q1 - q0, nmo, nmo))
        # ---------- (i,j) -> (p,q) ----------
        for i0 in range(0, nao, batch_ao):
            i1 = min(i0 + batch_ao, nao)
            Ci = mocoef_a[i0:i1, p0:p1]    # (i,p)
            for j0 in range(0, nao, batch_ao):
                j1 = min(j0 + batch_ao, nao)
                Cj = mocoef_a[j0:j1, q0:q1]  # (j,q)
                eri_ij = ijkl[i0:i1, j0:j1, :, :]  # (i,j,k,l)
                pqkl = np.einsum("ijkl,ip,jq->pqkl", eri_ij, Ci, Cj, optimize=True)
                # ---------- (k,l) -> (r,s) ----------
                for k0 in range(0, nao, batch_ao):
                    k1 = min(k0 + batch_ao, nao)
                    Ck = mocoef_b[k0:k1, :]  # (k,r)
                    for l0 in range(0, nao, batch_ao):
                        l1 = min(l0 + batch_ao, nao)
                        Cl = mocoef_b[l0:l1, :]  # (l,s)
                        pqrs_block += np.einsum("pqkl,kr,ls->pqrs", pqkl[:, :, k0:k1, l0:l1], Ck, Cl, optimize=True)
        # update final block
        pqrs[p0:p1, q0:q1, :, :] = pqrs_block
    t1 = time.time()
    if rank == 0:
        print(f"AO to MO transformation time for {stype}: {t1 - t0:.2f} seconds")
    comm.Barrier()
    chkf.close()
    return 0