from mpi4py import MPI
import h5py
import numpy as np
import time

def ao2mo_mpi(erifile, mocoef_x, stype):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    

    batch_pq = 20
    batch_ao = 20

    chkf = h5py.File(erifile, 'a', driver="mpio", comm=comm)
    eri = chkf["eri"]
    mocoef = chkf["mol_mocoef_a"]
    nao, nmo = mocoef.shape

    if "pqrs_new" in chkf:
        del chkf["pqrs_new"]
    pqrs_new = chkf.create_dataset("pqrs_new", shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=True)
    comm.Barrier()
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
            Ci = mocoef[i0:i1, p0:p1]    # (i,p)
            for j0 in range(0, nao, batch_ao):
                j1 = min(j0 + batch_ao, nao)
                Cj = mocoef[j0:j1, q0:q1]  # (j,q)
                eri_ij = eri[i0:i1, j0:j1, :, :]  # (i,j,k,l)
                pqkl = np.einsum("ijkl,ip,jq->pqkl", eri_ij, Ci, Cj, optimize=True)
                # ---------- (k,l) -> (r,s) ----------
                for k0 in range(0, nao, batch_ao):
                    k1 = min(k0 + batch_ao, nao)
                    Ck = mocoef[k0:k1, :]  # (k,r)
                    for l0 in range(0, nao, batch_ao):
                        l1 = min(l0 + batch_ao, nao)
                        Cl = mocoef[l0:l1, :]  # (l,s)
                        pqrs_block += np.einsum("pqkl,kr,ls->pqrs", pqkl[:, :, k0:k1, l0:l1], Ck, Cl, optimize=True)
        # Write final block once
        pqrs_new[p0:p1, q0:q1, :, :] = pqrs_block
    comm.Barrier()
    t1 = time.time()
    if rank == 0:
        print(f"Total AO→MO ERI transform time: {t1 - t0:.2f} s")
    chkf.close()
    return 0