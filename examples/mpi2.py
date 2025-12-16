from mpi4py import MPI
import h5py
import numpy as np
import time
import os

# ---------------- MPI setup ----------------
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

batch_pq = 20
batch_ao = 20

# ---------------- Open file ----------------
with h5py.File("molecule.h5", "a", driver="mpio", comm=comm) as chkf:

    eri = chkf["eri"]
    C = chkf["mol_mocoef_a"]

    nao, nmo = C.shape

    # ---------------- Output dataset ----------------
    if "pqrs_new" in chkf:
        del chkf["pqrs_new"]

    pqrs_new = chkf.create_dataset(
        "pqrs_new",
        shape=(nmo, nmo, nmo, nmo),
        dtype=np.float64,
        chunks=True
    )

    comm.Barrier()
    t0 = time.time()

    # ---------------- Build (p,q) block list ----------------
    pq_blocks = [
        (p0, q0)
        for p0 in range(0, nmo, batch_pq)
        for q0 in range(0, nmo, batch_pq)
    ]

    # ---------------- Main loop ----------------
    for idx, (p0, q0) in enumerate(pq_blocks):
        if idx % size != rank:
            continue

        p1 = min(p0 + batch_pq, nmo)
        q1 = min(q0 + batch_pq, nmo)

        # Allocate local result
        pqrs_block = np.zeros((p1 - p0, q1 - q0, nmo, nmo))

        # ---------- (i,j) -> (p,q) ----------
        for i0 in range(0, nao, batch_ao):
            i1 = min(i0 + batch_ao, nao)
            Ci = C[i0:i1, p0:p1]    # (i,p)

            for j0 in range(0, nao, batch_ao):
                j1 = min(j0 + batch_ao, nao)
                Cj = C[j0:j1, q0:q1]  # (j,q)

                # Read AO ERIs once
                eri_ij = eri[i0:i1, j0:j1, :, :]  # (i,j,k,l)

                # Contract i,j -> p,q
                pqkl = np.einsum(
                    "ijkl,ip,jq->pqkl",
                    eri_ij, Ci, Cj,
                    optimize=True
                )

                # ---------- (k,l) -> (r,s) ----------
                for k0 in range(0, nao, batch_ao):
                    k1 = min(k0 + batch_ao, nao)
                    Ck = C[k0:k1, :]  # (k,r)

                    for l0 in range(0, nao, batch_ao):
                        l1 = min(l0 + batch_ao, nao)
                        Cl = C[l0:l1, :]  # (l,s)

                        pqrs_block += np.einsum(
                            "pqkl,kr,ls->pqrs",
                            pqkl[:, :, k0:k1, l0:l1],
                            Ck, Cl,
                            optimize=True
                        )

        # Write final block once
        pqrs_new[p0:p1, q0:q1, :, :] = pqrs_block

    comm.Barrier()
    t1 = time.time()

    if rank == 0:
        print(f"Total AO→MO ERI transform time: {t1 - t0:.2f} s")

    # ---------------- Verification (optional) ----------------
    if rank == 0 and "pqrs_aa" in chkf:
        ref = chkf["pqrs_aa"][:]
        new = pqrs_new[:]
        print("||pqrs_ref - pqrs_new|| =", np.linalg.norm(ref - new))
