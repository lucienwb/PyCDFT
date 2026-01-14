from mpi4py import MPI
import h5py
import numpy as np
import time

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
with h5py.File("molecule.h5", "a", driver="mpio", comm=comm) as chkf:
    ijkl = chkf["eri"]
    mocoef = chkf["mol_mocoef_a"]
    nao, nmo = mocoef.shape

    batch_size = 10

    if 'pjkl_new' in chkf:
        del chkf['pjkl_new']
    if 'pqkl_new' in chkf:
        del chkf['pqkl_new']
    if 'pqrl_new' in chkf:
        del chkf['pqrl_new']
    if 'pqrs_new' in chkf:
        del chkf['pqrs_new']
    pjkl_new = chkf.create_dataset('pjkl_new', (nmo, nmo, nmo, nmo), dtype=np.float64, chunks=True)
    pqkl_new = chkf.create_dataset('pqkl_new', (nmo, nmo, nmo, nmo), dtype=np.float64, chunks=True)
    pqrl_new = chkf.create_dataset('pqrl_new', (nmo, nmo, nmo, nmo), dtype=np.float64, chunks=True)
    pqrs_new = chkf.create_dataset('pqrs_new', (nmo, nmo, nmo, nmo), dtype=np.float64, chunks=True)

    comm.Barrier()

    # ----------------------- i->p transformation -----------------------
    time_start = time.time()
    p_blocks = np.arange(0, nmo, batch_size)
    for p_idx, p_start in enumerate(p_blocks):
        if p_idx % size != rank:
            continue
        p_end = min(p_start + batch_size, nmo)
        pjkl_block = np.zeros((p_end - p_start, nao, nao, nao))
        for i_start in range(0, nao, batch_size):
            i_end = min(i_start + batch_size, nao)
            ijkl_slab = ijkl[i_start:i_end, :, :, :]
            coef_slab = mocoef[i_start:i_end, p_start:p_end]
            pjkl_block += np.einsum('ijkl,ip->pjkl', ijkl_slab, coef_slab, optimize=True)

        pjkl_new[p_start:p_end, :, :, :] = pjkl_block

    comm.Barrier()
    time_end = time.time()
    if rank == 0:
        print("transformation time i->p: {:.2f} seconds".format(time_end - time_start))

    # ----------------------- j->q transformation -----------------------
    time_start = time.time()
    q_blocks = np.arange(0, nmo, batch_size)
    for q_idx, q_start in enumerate(q_blocks):
        if q_idx % size != rank:
            continue
        q_end = min(q_start + batch_size, nmo)
        pqkl_block = np.zeros((nmo, q_end - q_start, nao, nao))
        for j_start in range(0, nao, batch_size):
            j_end = min(j_start + batch_size, nao)
            pjkl_slab = pjkl_new[:, j_start:j_end, :, :]
            coef_slab = mocoef[j_start:j_end, q_start:q_end]
            pqkl_block += np.einsum('pjkl,jq->pqkl', pjkl_slab, coef_slab, optimize=True)

        pqkl_new[:, q_start:q_end, :, :] = pqkl_block
    comm.Barrier()
    time_end = time.time()
    if rank == 0:
        print("transformation time j->q: {:.2f} seconds".format(time_end - time_start))

    # ----------------------- k->r transformation -----------------------
    time_start = time.time()
    r_blocks = np.arange(0, nmo, batch_size)
    for r_idx, r_start in enumerate(r_blocks):
        if r_idx % size != rank:
            continue
        r_end = min(r_start + batch_size, nmo)
        pqrl_block = np.zeros((nmo, nmo, r_end - r_start, nao))
        for k_start in range(0, nao, batch_size):
            k_end = min(k_start + batch_size, nao)
            pqkl_slab = pqkl_new[:, :, k_start:k_end, :]
            coef_slab = mocoef[k_start:k_end, r_start:r_end]
            pqrl_block += np.einsum('pqkl,kr->pqrl', pqkl_slab, coef_slab, optimize=True)

        pqrl_new[:, :, r_start:r_end, :] = pqrl_block
    comm.Barrier()
    time_end = time.time()
    if rank == 0:
        print("transformation time k->r: {:.2f} seconds".format(time_end - time_start))

    # ----------------------- l->s transformation -----------------------
    time_start = time.time()
    s_blocks = np.arange(0, nmo, batch_size)
    for s_idx, s_start in enumerate(s_blocks):
        if s_idx % size != rank:
            continue
        s_end = min(s_start + batch_size, nmo)
        pqrs_block = np.zeros((nmo, nmo, nmo, s_end - s_start))
        for l_start in range(0, nao, batch_size):
            l_end = min(l_start + batch_size, nao)
            pqrl_slab = pqrl_new[:, :, :, l_start:l_end]
            coef_slab = mocoef[l_start:l_end, s_start:s_end]
            pqrs_block += np.einsum('pqrl,ls->pqrs', pqrl_slab, coef_slab, optimize=True)

        pqrs_new[:, :, :, s_start:s_end] = pqrs_block
    comm.Barrier()
    time_end = time.time()
    if rank == 0:
        print("transformation time l->s: {:.2f} seconds".format(time_end - time_start))

    # ----------------------- Verify results -----------------------

    if rank == 0:
        ref = chkf['pjkl'][:]
        new = chkf['pjkl_new'][:]
        print("Difference between reference and new pjkl:", np.linalg.norm(ref - new))
        ref = chkf['pqkl'][:]
        new = chkf['pqkl_new'][:]
        print("Difference between reference and new pqkl:", np.linalg.norm(ref - new))
        ref = chkf['pqrl'][:]
        new = chkf['pqrl_new'][:]
        print("Difference between reference and new pqrl:", np.linalg.norm(ref - new))
        ref = chkf['pqrs_aa'][:]
        new = chkf['pqrs_new'][:]
        print("Difference between reference and new pqrs:", np.linalg.norm(ref - new))