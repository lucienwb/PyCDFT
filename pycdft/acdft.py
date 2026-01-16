import h5py
import time
from mpi4py import MPI
import numpy as np
from pyscf import scf, gto, dft, lib
from scipy.sparse.linalg import LinearOperator, cg, gmres, minres
# from scipy.linalg import pinv
# from numba import njit, prange
import dataio

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

def atomovlp(natm, nocc, nvir, moval, weights, wgt, degocc, degvir):
    aom = np.zeros((natm, nocc, nvir))
    for k in range(natm):
        for i in range(nocc):
            for j in range(nvir):
                aom[k, i, j] = np.sum(moval[:, i] * moval[:, j+nocc] * weights * wgt[:, k])
    ffaom = np.zeros((natm, nocc + nvir))
    for k in range(natm):
        for i in range(nocc + nvir):
            ffaom[k, i] = np.sum((moval[:, i]**2) * weights * wgt[:, k])
    # average ffaom
    for i in range(nocc-1, -1, -1):
        deg = degocc[i]
        if deg >= 2:
            count = int(deg) - 1
            start = max(i - count, 0)
            end = i + 1
            ffaom[:, start:end] = np.mean(ffaom[:, start:end], axis=1, keepdims=True)
    for i in range(nvir):
        deg = degvir[i]
        if deg >= 2:
            count = int(deg) - 1
            start = nocc + i
            end = min(nocc + i + count + 1, nocc + nvir)
            ffaom[:, start:end] = np.mean(ffaom[:, start:end], axis=1, keepdims=True)
    return aom, ffaom

def mat_aom(filename):
    chkf = h5py.File(filename, 'a')
    natom = chkf['scf/natom'][()]
    weights = chkf['scf/weights'][:]
    wgt = chkf['scf/wgt'][:, :]
    aoval = chkf['scf/aoval'][:, :]
    nocc_a = chkf['scf/nocc_a'][()]
    nvir_a = chkf['scf/nvir_a'][()]
    mocoef_a = chkf['scf/mocoef_a'][:, :]
    degocc_a = chkf['scf/degocc_a'][:]
    degvir_a = chkf['scf/degvir_a'][:]
    aom, ffaom = atomovlp(natom, nocc_a, nvir_a, np.dot(aoval, mocoef_a), weights, wgt, degocc_a, degvir_a)
    chkf['mat/aom_a'][:, :, :] = aom
    chkf['mat/ffaom_a'][:, :] = ffaom
    if chkf['scf/wfntyp'][()] == b'U':
        nocc_b = chkf['scf/nocc_b'][()]
        nvir_b = chkf['scf/nvir_b'][()]
        mocoef_b = chkf['scf/mocoef_b'][:, :]
        degocc_b = chkf['scf/degocc_b'][:]
        degvir_b = chkf['scf/degvir_b'][:]
        aom, ffaom = atomovlp(natom, nocc_b, nvir_b, np.dot(aoval, mocoef_b), weights, wgt, degocc_b, degvir_b)
        chkf['mat/aom_b'][:, :, :] = aom
        chkf['mat/ffaom_b'][:, :] = ffaom

    chkf.close()
    return 0

def ao2mo_mpi(filename, mocoef_a, mocoef_b, batch_mo, batch_ao, stype):

    chkf = h5py.File(filename, 'a', driver="mpio", comm=comm)

    assert mocoef_a.shape == mocoef_b.shape
    nao, nmo = mocoef_a.shape

    ijkl = chkf["mat/eri"]
    pqrs = chkf[f'mat/pqrs_{stype}']

    t0 = time.time()
    pq_blocks = [(p0, q0) for p0 in range(0, nmo, batch_mo) for q0 in range(0, nmo, batch_mo)]
    for idx, (p0, q0) in enumerate(pq_blocks):
        if idx % size != rank:
            continue
        p1 = min(p0 + batch_mo, nmo)
        q1 = min(q0 + batch_mo, nmo)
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

def ao2mo(filename, memlimit):

    dataio.pqrs_create_raw(filename, mpi=True)

    chkf = h5py.File(filename, 'a', driver='mpio', comm=comm)
    nmo = chkf['scf/nmo'][()]
    mocoef_a = chkf['scf/mocoef_a'][:, :]
    if chkf['scf/wfntyp'][()] == b'U':
        mocoef_b = chkf['scf/mocoef_b'][:, :]
    else:
        mocoef_b = None
    chkf.close()

    moao = int(0.8 * memlimit * 1024 * 1024 / 8 / nmo / nmo / 2)
    batch_mo = min(int(np.sqrt(moao * 6 / 4)), nmo)
    batch_ao = min(int(np.sqrt(moao * 4 / 6)), nmo)
    if rank == 0:
        print(f"  Using batch_mo = {batch_mo} / {nmo}, batch_ao = {batch_ao} / {nmo}, product = {batch_mo * batch_ao} / {moao}")
    comm.Barrier()

    ao2mo_mpi(filename, mocoef_a, mocoef_a, batch_mo, batch_ao, stype='aa')
    if mocoef_b is not None:
        ao2mo_mpi(filename, mocoef_a, mocoef_b, batch_mo, batch_ao, stype='ab')
        ao2mo_mpi(filename, mocoef_b, mocoef_b, batch_mo, batch_ao, stype='bb')
    comm.Barrier()

    if rank == 0:
        dataio.pqrs_compress_gzip(filename, mpi=False)
    comm.Barrier()
    return 0

def mat_cp_add_jk(filename):

    chkf = h5py.File(filename, 'a', driver='mpio', comm=comm)
    alpha = chkf['scf/dfa_xx'][()]
    nocc_a = chkf['scf/nocc_a'][()]
    nmo = chkf['scf/nmo'][()]
    if chkf['scf/wfntyp'][()] == b'U':
        nocc_b = chkf['scf/nocc_b'][()]
        nvir_b = chkf['scf/nvir_b'][()]
        coef = 2
    else:
        nocc_b = None
        nvir_b = None
        coef = 4

    chkf.create_dataset('mat/eri_buf', shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo, nmo)) # change later to use less memory
    # Add J, K for alpha spin
    pqrs_aa = chkf['mat/pqrs_aa']
    mat_cp_aa_full = chkf['mat/eri_buf']
    for i in range(0, nmo):
        if i % size != rank:
            continue
        slab = pqrs_aa[i:i+1, :, :, :]
        mat_cp_aa_full[i, :, :, :] = coef * slab - alpha * slab.transpose(0,3,2,1) - alpha * slab.transpose(0,2,1,3)
    # truncate pqrs to iajb
    mat_cp_aa = chkf['mat/cp_aa']
    for i in range(0, nocc_a):
        if i % size != rank:
            continue
        mat_cp_aa[i, :, :, :] = mat_cp_aa_full[i, nocc_a:, :nocc_a, nocc_a:]
    if nocc_b is not None and nvir_b is not None:
        # Add J for mix spin
        pqrs_ab = chkf['mat/pqrs_ab']
        mat_cp_ab_full = chkf['mat/eri_buf']
        for i in range(0, nmo):
            if i % size != rank:
                continue
            mat_cp_ab_full[i, :, :, :] = 2 * pqrs_ab[i, :, :, :]
        # truncate pqrs to iajb
        mat_cp_ab = chkf['mat/cp_ab']
        for i in range(0, nocc_a):
            if i % size != rank:
                continue
            mat_cp_ab[i, :, :, :] = mat_cp_ab_full[i, nocc_a:, :nocc_b, nocc_b:]
        # Add J, K for beta spin
        pqrs_bb = chkf['mat/pqrs_bb']
        mat_cp_bb_full = chkf['mat/eri_buf']
        mat_cp_bb_full[...] = 0.0
        for i in range(0, nmo):
            if i % size != rank:
                continue
            slab = pqrs_bb[i:i+1, :, :, :]
            mat_cp_bb_full[i, :, :, :] = 2 * slab - alpha * slab.transpose(0,3,2,1) - alpha * slab.transpose(0,2,1,3)
        # truncate pqrs to iajb
        mat_cp_bb = chkf['mat/cp_bb']
        for i in range(0, nocc_b):
            if i % size != rank:
                continue
            mat_cp_bb[i, :, :, :] = mat_cp_bb_full[i, nocc_b:, :nocc_b, nocc_b:]
    comm.Barrier()

    del chkf['mat/eri_buf']
    chkf.close()
    return 0

def mat_cp_add_epsilon(filename):
    # Open file
    chkf = h5py.File(filename, 'a', driver='mpio', comm=comm)
    nocc_a = chkf['scf/nocc_a'][()]
    nvir_a = chkf['scf/nvir_a'][()]
    moene_a = chkf['scf/moene_a'][:]
    if chkf['scf/wfntyp'][()] == b'U':
        nocc_b = chkf['scf/nocc_b'][()]
        nvir_b = chkf['scf/nvir_b'][()]
        moene_b = chkf['scf/moene_b'][:]
    else:
        nocc_b = None
        nvir_b = None
        moene_b = None

    # Add energy difference to alpha spin
    mat_cp_aa = chkf['mat/cp_aa']
    for i in range(nocc_a):
        if i % size != rank:
            continue
        for a in range(nvir_a):
            tmp = mat_cp_aa[i, a, i, a]
            mat_cp_aa[i, a, i, a] = tmp + moene_a[nocc_a + a] - moene_a[i]
    # Add energy difference to beta spin
    if moene_b is not None:
        mat_cp_bb = chkf['mat/cp_bb']
        for i in range(nocc_b):
            if i % size != rank:
                continue
            for a in range(nvir_b):
                tmp = mat_cp_bb[i, a, i, a]
                mat_cp_bb[i, a, i, a] = tmp + moene_b[nocc_b + a] - moene_b[i]
    comm.Barrier()
    chkf.close()
    return 0

def add_fxc_aa(filename, moval, fxc, weights, nocc, batch, spin='aa'):
    if spin not in ('aa', 'bb'):
        raise ValueError("spin must be 'aa' or 'bb'")

    chkf = h5py.File(filename, 'a', driver='mpio', comm=comm)

    if 'cp_ab'in chkf['mat']:
        coef = 2
    else:
        coef = 4

    mat_cp = chkf[f'mat/cp_{spin}']
    Co = moval[:, :nocc]
    Cv = moval[:, nocc:]

    block_list = [(p, q) for p in range(0, nocc, batch) for q in range(0, nocc, batch)]

    for idx, (i0, j0) in enumerate(block_list):
        if idx % size != rank:
            continue
        i1 = min(i0 + batch, nocc)
        j1 = min(j0 + batch, nocc)
        Co_i = Co[:, i0:i1]
        Co_j = Co[:, j0:j1]
        temp = coef * np.einsum('pi,pa,p,pj,pb,p->iajb',
                             Co_i, Cv, fxc, Co_j, Cv, weights,
                             optimize=True)
        # Add, add transpose
        mat_cp[i0:i1, :, j0:j1, :] += temp

    comm.Barrier()
    chkf.close()
    return 0

def add_fxc_ab(filename, moval_a, moval_b, fxc, weights, nocc_a, nocc_b, batch):
    chkf = h5py.File(filename, 'a', driver='mpio', comm=comm)

    mat_cp = chkf['mat/cp_ab']
    Co_a = moval_a[:, :nocc_a]
    Cv_a = moval_a[:, nocc_a:]
    Co_b = moval_b[:, :nocc_b]
    Cv_b = moval_b[:, nocc_b:]

    block_list = [(p, q) for p in range(0, nocc_a, batch) for q in range(0, nocc_b, batch)]

    for idx, (i0, j0) in enumerate(block_list):
        if idx % size != rank:
            continue
        i1 = min(i0 + batch, nocc_a)
        j1 = min(j0 + batch, nocc_b)
        Co_i_a = Co_a[:, i0:i1]
        Co_j_b = Co_b[:, j0:j1]
        temp = 2.0 * np.einsum('pi,pa,p,pj,pb,p->iajb',
                        Co_i_a, Cv_a, fxc, Co_j_b, Cv_b, weights,
                        optimize=True)
        mat_cp[i0:i1, :, j0:j1, :] += temp

    comm.Barrier()
    chkf.close()
    return 0

def mat_cp_add_fxc(filename, memlimit):
    chkf = h5py.File(filename, 'a', driver='mpio', comm=comm)
    nocc_a = chkf['scf/nocc_a'][()]
    mocoef_a = chkf['scf/mocoef_a'][:, :]
    nmo = mocoef_a.shape[1]
    aoval = chkf['scf/aoval'][:, :]
    weights = chkf['scf/weights'][:]
    if chkf['scf/wfntyp'][()] == b'U':
        nocc_b = chkf['scf/nocc_b'][()]
        mocoef_b = chkf['scf/mocoef_b'][:, :]
        fxc = chkf['scf/dfa_fxc'][:, :]
    else:
        nocc_b = None
        mocoef_b = None
        fxc = chkf['scf/dfa_fxc'][:]
    chkf.close()

    batch_max = int(np.sqrt(0.8 * memlimit * 1024 * 1024 / 8 / nmo / nmo / 2))
    if nocc_a < size:
        batch_idl = nocc_a
    else:
        batch_idl = nocc_a // size
    batch_size = min(batch_max, batch_idl)
    
    if rank == 0:
        print(f"  Using batch_size = {batch_size} / {nocc_a}")

    moval_a = np.dot(aoval, mocoef_a)
    moval_b = None
    if mocoef_b is not None:
        moval_b = np.dot(aoval, mocoef_b)

    if moval_b is not None and nocc_b is not None:
        add_fxc_aa(filename, moval_a, fxc[:,0], weights, nocc_a, batch_size, spin='aa')
        add_fxc_ab(filename, moval_a, moval_b, fxc[:,1], weights, nocc_a, nocc_b, batch_size)
        add_fxc_aa(filename, moval_b, fxc[:,2], weights, nocc_b, batch_size, spin='bb')
    else:
        add_fxc_aa(filename, moval_a, fxc, weights, nocc_a, batch_size, spin='aa')

    return 0

def mat_orbs_add_fxc_aa(filename, fxc, aoval, mocoef, weights, spin='aa'):
    if spin not in ('aa', 'bb'):
        raise ValueError("spin must be 'aa' or 'bb'")

    chkf = h5py.File(filename, 'a')

    if 'fukui_ab'in chkf['mat']:
        coef = 2
    else:
        coef = 4

    moval = np.dot(aoval, mocoef)

    mat_fukui = chkf[f'mat/fukui_{spin}']
    mat_eta = chkf[f'mat/eta_{spin}']
    mat_eta_4f = chkf[f'mat/eta_4f_{spin}']
    nmo, nocc, nvir = mat_fukui.shape

    buf = np.einsum('pf,pf,p,pi,pa,p->fia',
                     moval, moval, fxc, moval[:, :nocc], moval[:, nocc:], weights, optimize=True)
    mat_fukui[:] = np.asarray(mat_fukui) + coef * buf
    mat_eta[:] = np.asarray(mat_eta) + buf

    buf = np.einsum('pf,pf,p,pg,pg,p->fg',
                     moval, moval, fxc, moval, moval, weights, optimize=True)
    mat_eta_4f[:] = np.asarray(mat_eta_4f) + buf

    chkf.close()
    return 0

def mat_orbs_add_fxc_ab(filename, fxc, aoval, mocoef_a, mocoef_b, nocc_a, nocc_b, weights, spin='ab'):

    chkf = h5py.File(filename, 'a')

    moval_a = np.dot(aoval, mocoef_a)
    moval_b = np.dot(aoval, mocoef_b)

    mat_fukui = chkf[f'mat/fukui_{spin}']
    mat_eta = chkf[f'mat/eta_{spin}']
    mat_eta_4f = chkf[f'mat/eta_4f_{spin}']
    if spin == 'ab':
        buf = np.einsum('pf,pf,p,pi,pa,p->fia',
                        moval_a, moval_a, fxc, moval_b[:, :nocc_b], moval_b[:, nocc_b:], weights, optimize=True)
        mat_fukui[:] = np.asarray(mat_fukui) + 2 * buf
        mat_eta[:] = np.asarray(mat_eta) + buf
        buf = np.einsum('pf,pf,p,pg,pg,p->fg',
                        moval_a, moval_a, fxc, moval_b, moval_b, weights, optimize=True)
        mat_eta_4f[:] = np.asarray(mat_eta_4f) + buf

    elif spin == 'ba':
        buf = np.einsum('pf,pf,p,pi,pa,p->fia',
                        moval_b, moval_b, fxc, moval_a[:, :nocc_a], moval_a[:, nocc_a:], weights, optimize=True)
        mat_fukui[:] = np.asarray(mat_fukui) + 2 * buf
        mat_eta[:] = np.asarray(mat_eta) + buf
        buf = np.einsum('pf,pf,p,pg,pg,p->fg',
                        moval_b, moval_b, fxc, moval_a, moval_a, weights, optimize=True)
        mat_eta_4f[:] = np.asarray(mat_eta_4f) + buf

    chkf.close()
    return 0

def mat_orbs_deg_avg(filename, degocc_a, degvir_a, degocc_b, degvir_b, nocc_a, nvir_a, nocc_b, nvir_b):

    chkf = h5py.File(filename, 'a')

    mat_fukui_aa = chkf['mat/fukui_aa']
    mat_eta_aa = chkf['mat/eta_aa']
    mat_eta_xx_aa = chkf['mat/eta_xx_aa']
    mat_eta_4f_aa = chkf['mat/eta_4f_aa']

    for i in range(nocc_a-1, -1, -1):
        deg = degocc_a[i]
        if deg >= 2:
            count = int(deg) - 1
            start = max(i - count, 0)
            end = i + 1
            mat_fukui_aa[start:end] = np.mean(mat_fukui_aa[start:end], axis=0, keepdims=True)
            mat_eta_aa[start:end] = np.mean(mat_eta_aa[start:end], axis=0, keepdims=True)
            mat_eta_xx_aa[start:end] = np.mean(mat_eta_xx_aa[start:end], axis=0, keepdims=True)
            mat_eta_4f_aa[start:end, :] = np.mean(mat_eta_4f_aa[start:end, :], axis=0, keepdims=True)
            mat_eta_4f_aa[:, start:end] = np.mean(mat_eta_4f_aa[:, start:end], axis=1, keepdims=True)

    for i in range(nvir_a):
        deg = degvir_a[i]
        if deg >= 2:
            count = int(deg) - 1
            start = nocc_a + i
            end = min(nocc_a + i + count + 1, nocc_a + nvir_a)
            mat_fukui_aa[start:end] = np.mean(mat_fukui_aa[start:end], axis=0, keepdims=True)
            mat_eta_aa[start:end] = np.mean(mat_eta_aa[start:end], axis=0, keepdims=True)
            mat_eta_xx_aa[start:end] = np.mean(mat_eta_xx_aa[start:end], axis=0, keepdims=True)
            mat_eta_4f_aa[start:end, :] = np.mean(mat_eta_4f_aa[start:end, :], axis=0, keepdims=True)
            mat_eta_4f_aa[:, start:end] = np.mean(mat_eta_4f_aa[:, start:end], axis=1, keepdims=True)

    if degocc_b is not None and nocc_b is not None and nvir_b is not None:
        mat_fukui_ab = chkf['mat/fukui_ab']  
        mat_eta_ab = chkf['mat/eta_ab']      
        mat_fukui_ba = chkf['mat/fukui_ba']  
        mat_eta_ba = chkf['mat/eta_ba']      
        mat_fukui_bb = chkf['mat/fukui_bb']  
        mat_eta_bb = chkf['mat/eta_bb']      
        mat_eta_xx_bb = chkf['mat/eta_xx_bb']
        mat_eta_4f_ab = chkf['mat/eta_4f_ab']
        mat_eta_4f_ba = chkf['mat/eta_4f_ba']
        mat_eta_4f_bb = chkf['mat/eta_4f_bb']

        for i in range(nocc_a-1, -1, -1):
            deg = degocc_a[i]
            if deg >= 2:
                count = int(deg) - 1
                start = max(i - count, 0)
                end = i + 1
                mat_fukui_ab[start:end] = np.mean(mat_fukui_ab[start:end], axis=0, keepdims=True)
                mat_eta_ab[start:end] = np.mean(mat_eta_ab[start:end], axis=0, keepdims=True)
                mat_eta_4f_ab[start:end, :] = np.mean(mat_eta_4f_ab[start:end, :], axis=0, keepdims=True)
                mat_eta_4f_ba[:, start:end] = np.mean(mat_eta_4f_ba[:, start:end], axis=1, keepdims=True)

        for i in range(nvir_a):
            deg = degvir_a[i]
            if deg >= 2:
                count = int(deg) - 1
                start = nocc_a + i
                end = min(nocc_a + i + count + 1, nocc_a + nvir_a)
                mat_fukui_ab[start:end] = np.mean(mat_fukui_ab[start:end], axis=0, keepdims=True)
                mat_eta_ab[start:end] = np.mean(mat_eta_ab[start:end], axis=0, keepdims=True)
                mat_eta_4f_ab[start:end, :] = np.mean(mat_eta_4f_ab[start:end, :], axis=0, keepdims=True)
                mat_eta_4f_ba[:, start:end] = np.mean(mat_eta_4f_ba[:, start:end], axis=1, keepdims=True)

        for i in range(nocc_b-1, -1, -1):
            deg = degocc_b[i]
            if deg >= 2:
                count = int(deg) - 1
                start = max(i - count, 0)
                end = i + 1
                mat_fukui_bb[start:end] = np.mean(mat_fukui_bb[start:end], axis=0, keepdims=True)
                mat_eta_bb[start:end] = np.mean(mat_eta_bb[start:end], axis=0, keepdims=True)
                mat_fukui_ba[start:end] = np.mean(mat_fukui_ba[start:end], axis=0, keepdims=True)
                mat_eta_ba[start:end] = np.mean(mat_eta_ba[start:end], axis=0, keepdims=True)
                mat_eta_xx_bb[start:end] = np.mean(mat_eta_xx_bb[start:end], axis=0, keepdims=True)
                mat_eta_4f_ab[:, start:end] = np.mean(mat_eta_4f_ab[:, start:end], axis=1, keepdims=True)
                mat_eta_4f_ba[start:end, :] = np.mean(mat_eta_4f_ba[start:end, :], axis=0, keepdims=True)
                mat_eta_4f_bb[start:end, :] = np.mean(mat_eta_4f_bb[start:end, :], axis=0, keepdims=True)
                mat_eta_4f_bb[:, start:end] = np.mean(mat_eta_4f_bb[:, start:end], axis=1, keepdims=True)

        for i in range(nvir_b):
            deg = degvir_b[i]
            if deg >= 2:
                count = int(deg) - 1
                start = nocc_b + i
                end = min(nocc_b + i + count + 1, nocc_b + nvir_b)
                mat_fukui_bb[start:end] = np.mean(mat_fukui_bb[start:end], axis=0, keepdims=True)
                mat_eta_bb[start:end] = np.mean(mat_eta_bb[start:end], axis=0, keepdims=True)
                mat_fukui_ba[start:end] = np.mean(mat_fukui_ba[start:end], axis=0, keepdims=True)
                mat_eta_ba[start:end] = np.mean(mat_eta_ba[start:end], axis=0, keepdims=True)
                mat_eta_xx_bb[start:end] = np.mean(mat_eta_xx_bb[start:end], axis=0, keepdims=True)
                mat_eta_4f_ab[:, start:end] = np.mean(mat_eta_4f_ab[:, start:end], axis=1, keepdims=True)
                mat_eta_4f_ba[start:end, :] = np.mean(mat_eta_4f_ba[start:end, :], axis=0, keepdims=True)
                mat_eta_4f_bb[start:end, :] = np.mean(mat_eta_4f_bb[start:end, :], axis=0, keepdims=True)
                mat_eta_4f_bb[:, start:end] = np.mean(mat_eta_4f_bb[:, start:end], axis=1, keepdims=True)

    chkf.close()

    return 0

def mat_orbs(filename):

    chkf = h5py.File(filename, 'a')
    alpha = chkf['scf/dfa_xx'][()]
    aoval = chkf['scf/aoval'][:, :]
    weights = chkf['scf/weights'][:]
    nocc_a = chkf['scf/nocc_a'][()]
    nvir_a = chkf['scf/nvir_a'][()]
    mocoef_a = chkf['scf/mocoef_a'][:, :]
    degocc_a = chkf['scf/degocc_a'][:]
    degvir_a = chkf['scf/degvir_a'][:]
    if chkf['scf/wfntyp'][()] == b'U':
        nocc_b = chkf['scf/nocc_b'][()]
        nvir_b = chkf['scf/nvir_b'][()]
        mocoef_b = chkf['scf/mocoef_b'][:, :]
        degocc_b = chkf['scf/degocc_b'][:]
        degvir_b = chkf['scf/degvir_b'][:]
        fxc = chkf['scf/dfa_fxc'][:, :]
    else:
        nocc_b = None
        nvir_b = None
        mocoef_b = None
        degocc_b = None
        degvir_b = None
        fxc = chkf['scf/dfa_fxc'][:]

    nmo = nocc_a + nvir_a
    if 'pqrs_ab'in chkf['mat']:
        coef = 2
    else:
        coef = 4

    # aa: (fa,fa|ia,aa) (fa,fa|ga,ga)
    pqrs_aa = chkf['mat/pqrs_aa']
    mat_fukui_aa = chkf['mat/fukui_aa']
    mat_eta_aa = chkf['mat/eta_aa']
    mat_eta_4f_aa = chkf['mat/eta_4f_aa']
    mat_eta_xx_aa = chkf['mat/eta_xx_aa']
    for i in range(nmo):
        mat_fukui_aa[i] = coef * pqrs_aa[i, i, :nocc_a, nocc_a:] - 2 * alpha * pqrs_aa[i, :nocc_a, i, nocc_a:]
        mat_eta_aa[i] = pqrs_aa[i, i, :nocc_a, nocc_a:]
        mat_eta_xx_aa[i] = pqrs_aa[i, :, i, :]
        for j in range(nmo):
            mat_eta_4f_aa[i, j] = pqrs_aa[i, i, j, j] 
    
    if nocc_b is not None and nvir_b is not None:
        pqrs_ab = chkf['mat/pqrs_ab']
        pqrs_bb = chkf['mat/pqrs_bb']
        # ab: (fa,fa|ib,ab) (fa,fa|gb,gb)
        mat_fukui_ab = chkf['mat/fukui_ab']
        mat_eta_ab = chkf['mat/eta_ab']
        mat_eta_4f_ab = chkf['mat/eta_4f_ab']
        for i in range(nmo):
            mat_fukui_ab[i, :, :] = 2 * pqrs_ab[i, i, :nocc_b, nocc_b:]
            mat_eta_ab[i, :, :] = pqrs_ab[i, i, :nocc_b, nocc_b:]
            for j in range(nmo):
                mat_eta_4f_ab[i, j] = pqrs_ab[i, i, j, j]
        # ba: (fb,fb|ia,aa) (fb,fb|ga,ga)
        mat_fukui_ba = chkf['mat/fukui_ba']
        mat_eta_ba = chkf['mat/eta_ba']
        mat_eta_4f_ba = chkf['mat/eta_4f_ba']
        for i in range(nmo):
            mat_fukui_ba[i] = 2 * pqrs_ab[:nocc_a, nocc_a:, i, i]
            mat_eta_ba[i] = pqrs_ab[:nocc_a, nocc_a:, i, i]
            for j in range(nmo):
                mat_eta_4f_ba[i, j] = pqrs_ab[j, j, i, i]
        # bb: (fb,fb|ib,ab) (fb,fb|gb,gb)
        mat_fukui_bb = chkf['mat/fukui_bb']
        mat_eta_bb = chkf['mat/eta_bb']
        mat_eta_4f_bb = chkf['mat/eta_4f_bb']
        mat_eta_xx_bb = chkf['mat/eta_xx_bb']
        for i in range(nmo):
            mat_fukui_bb[i] = 2 * pqrs_bb[i, i, :nocc_b, nocc_b:] - 2 * alpha * pqrs_bb[i, :nocc_b, nocc_b:, i]
            mat_eta_bb[i] = pqrs_bb[i, i, :nocc_b, nocc_b:]
            mat_eta_xx_bb[i] = pqrs_bb[i, :, i, :]
            for j in range(nmo):
                mat_eta_4f_bb[i, j] = pqrs_bb[i, i, j, j]

    chkf.close()

    # add fxc to orbital matrices
    if mocoef_b is not None and nocc_b is not None:
        mat_orbs_add_fxc_aa(filename, fxc[:,0], aoval, mocoef_a, weights, spin='aa')
        mat_orbs_add_fxc_ab(filename, fxc[:,1], aoval, mocoef_a, mocoef_b, nocc_a, nocc_b, weights, spin='ab')
        mat_orbs_add_fxc_ab(filename, fxc[:,1], aoval, mocoef_a, mocoef_b, nocc_a, nocc_b, weights, spin='ba')
        mat_orbs_add_fxc_aa(filename, fxc[:,2], aoval, mocoef_a, weights, spin='bb')
    else:
        mat_orbs_add_fxc_aa(filename, fxc, aoval, mocoef_a, weights, spin='aa')

    # average the degeneracy 
    mat_orbs_deg_avg(filename, degocc_a, degvir_a, degocc_b, degvir_b, nocc_a, nvir_a, nocc_b, nvir_b)

    return 0

def cg_prec_pure(fp):
    nocc_a = fp['scf/nocc_a'][()]
    nvir_a = fp['scf/nvir_a'][()]
    mat_cp = fp['mat/cp_aa']

    prec = np.zeros((nocc_a * nvir_a,), dtype=np.float64)
    for i in range(nocc_a):
        for a in range(nvir_a):
            prec[i * nvir_a + a] = mat_cp[i, a, i, a]
    prec = 1.0 / prec
    return prec

def cg_prec_mix(fp):
    nocc_a = fp['scf/nocc_a'][()]
    nvir_a = fp['scf/nvir_a'][()]
    nocc_b = fp['scf/nocc_b'][()]
    nvir_b = fp['scf/nvir_b'][()]
    mat_cp_aa = fp['mat/cp_aa']
    mat_cp_bb = fp['mat/cp_bb']

    prec = np.zeros((nocc_a * nvir_a + nocc_b * nvir_b), dtype=np.float64)
    for i in range(nocc_a):
        for a in range(nvir_a):
            prec[i * nvir_a + a] = mat_cp_aa[i, a, i, a]
    for i in range(nocc_b):
        for a in range(nvir_b):
            prec[nocc_a * nvir_a + i * nvir_b + a] = mat_cp_bb[i, a, i, a]
    prec = 1.0 / prec
    return prec

def mat_u_mk_pure(filename):
    chkf = h5py.File(filename, 'a', driver='mpio', comm=comm)

    mat_cp = chkf['mat/cp_aa']
    mat_fukui = chkf['mat/fukui_aa']
    nmo, nocc, nvir = mat_fukui.shape
    mat_u_mk_aa = chkf['mat/u_mk_aa']

    prec = cg_prec_pure(chkf)

    def apply_prec(v):
        return prec * v

    prec_op = LinearOperator((nocc * nvir, nocc * nvir), matvec=apply_prec, dtype=np.float64)

    # define conjugate gradient method
    def matvec_mk_pure(x_1d):
        x_2d = x_1d.reshape(nocc, nvir)
        y_2d = np.zeros((nocc, nvir))
        for i in range(nocc):
            for a in range(nvir):
                mat_cp_block = mat_cp[i, a, :, :][:]
                y_2d[i, a] = np.einsum('jb,jb->', mat_cp_block, x_2d)
        return y_2d.ravel()

    op = LinearOperator((nocc * nvir, nocc * nvir), matvec=matvec_mk_pure, dtype=np.float64)

    if rank == 0:
        print(f"Starting to solve close shell MU=K type CP-SCF equation:")
    comm.Barrier()

    for i in range(nmo):
        if i % size != rank:
            continue
        print(f"  Rank {rank}: Orbital {i+1} / {nmo}")
        rhs = mat_fukui[i].astype(np.float64).ravel()

        sol, info = cg(op, rhs, M=prec_op, rtol=1e-7, atol=1e-10, maxiter=800)
        
        if info > 0:
            print(f"    [!] Rank {rank}: Orbital {i+1} CG not converged after {info} iter")
        if info < 0:
            print(f"    [!] Rank {rank}: Orbital {i+1} CG failed (info={info})")
            
        mat_u_mk_aa[i] = sol.reshape(nocc, nvir)
    
    comm.Barrier()
    chkf.close()
    return 0

def mat_u_mk_mix(filename):
    chkf = h5py.File(filename, 'a', driver='mpio', comm=comm)
    mat_cp_aa = chkf['mat/cp_aa']
    mat_cp_ab = chkf['mat/cp_ab']
    mat_cp_bb = chkf['mat/cp_bb']
    mat_fukui_aa = chkf['mat/fukui_aa']
    mat_fukui_ab = chkf['mat/fukui_ab']
    mat_fukui_ba = chkf['mat/fukui_ba']
    mat_fukui_bb = chkf['mat/fukui_bb']
    nmo, nocc_a, nvir_a = mat_fukui_aa.shape
    nmo, nocc_b, nvir_b = mat_fukui_bb.shape
    # first iter-solver
    mat_u_mk_aa = chkf['mat/u_mk_aa']
    mat_u_mk_ab = chkf['mat/u_mk_ab']
    # second iter-solver
    mat_u_mk_ba = chkf['mat/u_mk_ba']
    mat_u_mk_bb = chkf['mat/u_mk_bb']

    prec = cg_prec_mix(chkf)

    def apply_prec(v):
        return prec * v
    
    prec_op = LinearOperator((nocc_a * nvir_a + nocc_b * nvir_b, nocc_a * nvir_a + nocc_b * nvir_b), matvec=apply_prec, dtype=np.float64)

    # define conjugate gradient method
    def matvec_mk_mix(x_1d):
        x_2d_a = x_1d[:nocc_a * nvir_a].reshape(nocc_a, nvir_a)
        x_2d_b = x_1d[nocc_a * nvir_a:].reshape(nocc_b, nvir_b)
        y_2d_a = np.zeros_like(x_2d_a)
        y_2d_b = np.zeros_like(x_2d_b)
        # mat_cp_aa * k_a + mat_cp_ba * k_b
        for i in range(nocc_a):
            for a in range(nvir_a):
                mat_cp_block = mat_cp_aa[:, :, i, a][:]
                y_2d_a[i, a] = np.einsum('jb,jb->', mat_cp_block, x_2d_a)
                mat_cp_block = mat_cp_ab[i, a, :, :][:]
                y_2d_a[i, a] += np.einsum('jb,jb->', mat_cp_block, x_2d_b)

        # mat_cp_bb * k_b + mat_cp_ab * k_a
        for i in range(nocc_b):
            for a in range(nvir_b):
                mat_cp_block = mat_cp_bb[:, :, i, a][:]
                y_2d_b[i, a] = np.einsum('jb,jb->', mat_cp_block, x_2d_b)
                mat_cp_block = mat_cp_ab[:, :, i, a][:]
                y_2d_b[i, a] += np.einsum('jb,jb->', mat_cp_block, x_2d_a)

        return np.concatenate((y_2d_a.ravel(), y_2d_b.ravel()))

    op = LinearOperator((nocc_a * nvir_a + nocc_b * nvir_b, nocc_a * nvir_a + nocc_b * nvir_b), matvec=matvec_mk_mix, dtype=np.float64)

    if rank == 0:
        print(f"Starting to solve open shell MU=K type CP-SCF equation:")
    comm.Barrier()

    for i in range(nmo):
        if i % size != rank:
            continue
        print(f"  Rank {rank}: Orbital {i+1} / {nmo}")
        rhs1_a = mat_fukui_aa[i].astype(np.float64)
        rhs1_b = mat_fukui_ab[i].astype(np.float64)
        rhs1 = np.concatenate((rhs1_a.ravel(), rhs1_b.ravel()))
        rhs2_a = mat_fukui_ba[i].astype(np.float64)
        rhs2_b = mat_fukui_bb[i].astype(np.float64)
        rhs2 = np.concatenate((rhs2_a.ravel(), rhs2_b.ravel()))

        sol1, info1 = cg(op, rhs1, M=prec_op, rtol=1e-7, atol=1e-10, maxiter=1000)
        sol2, info2 = cg(op, rhs2, M=prec_op, rtol=1e-7, atol=1e-10, maxiter=1000)

        if info1 > 0:
            print(f"    [!] Rank {rank}: Orbtial {i+1} CG not converged for alpha spin after {info1} iter")
        if info2 > 0:
            print(f"    [!] Rank {rank}: Orbtial {i+1} CG not converged for beta spin after {info2} iter")
        if info1 < 0:
            print(f"    [!] Rank {rank}: Orbtial {i+1} CG failed for alpha spin (info={info1})")
        if info2 < 0:
            print(f"    [!] Rank {rank}: Orbtial {i+1} CG failed for beta spin (info={info2})")
        
        mat_u_mk_aa[i] = sol1[:nocc_a * nvir_a].reshape(nocc_a, nvir_a)
        mat_u_mk_ab[i] = sol1[nocc_a * nvir_a:].reshape(nocc_b, nvir_b)
        mat_u_mk_ba[i] = sol2[:nocc_a * nvir_a].reshape(nocc_a, nvir_a)
        mat_u_mk_bb[i] = sol2[nocc_a * nvir_a:].reshape(nocc_b, nvir_b)

    comm.Barrier()
    chkf.close()
    return 0

def mat_u_ms_pure(filename):
    chkf = h5py.File(filename, 'a', driver='mpio', comm=comm)
    mat_cp = chkf['mat/cp_aa']
    aom = chkf['mat/aom_a']
    natm, nocc, nvir = aom.shape
    mat_u_ms_a = chkf['mat/u_ms_a']

    prec = cg_prec_pure(chkf)

    def apply_prec(v):
        return prec * v
    
    prec_op = LinearOperator((nocc * nvir, nocc * nvir), matvec=apply_prec, dtype=np.float64)

    # define conjugate gradient method
    def matvec_ms_pure(x_1d):
        x_2d = x_1d.reshape(nocc, nvir)
        y_2d = np.zeros((nocc, nvir))
        for i in range(nocc):
            for a in range(nvir):
                mat_cp_block = mat_cp[i, a, :, :][:]
                y_2d[i, a] = np.einsum('jb,jb->', mat_cp_block, x_2d)
        return y_2d.ravel()

    op = LinearOperator((nocc * nvir, nocc * nvir), matvec=matvec_ms_pure, dtype=np.float64)

    if rank == 0:
        print(f"Starting to solve close shell MU=S type CP-SCF equation:")
    comm.Barrier()

    for i in range(natm):
        if i % size != rank:
            continue
        print(f"  Rank {rank}: Atom {i+1} / {natm}")
        rhs = aom[i].astype(np.float64).ravel()

        sol, info = cg(op, rhs, M=prec_op, rtol=1e-7, atol=1e-10, maxiter=1000)
        
        if info > 0:
            print(f"    [!] Rank {rank}: Atom {i+1} CG not converged after {info} iter")
        if info < 0:
            print(f"    [!] Rank {rank}: Atom {i+1} CG failed (info={info})")
            
        mat_u_ms_a[i] = sol.reshape(nocc, nvir)
    comm.Barrier()
    chkf.close()
    return 0

def mat_u_ms_mix(filename):
    chkf = h5py.File(filename, 'a', driver='mpio', comm=comm)
    mat_cp_aa = chkf['mat/cp_aa']
    mat_cp_ab = chkf['mat/cp_ab']
    mat_cp_bb = chkf['mat/cp_bb']
    aom_a = chkf['mat/aom_a']
    aom_b = chkf['mat/aom_b']
    natm, nocc_a, nvir_a = aom_a.shape
    natm, nocc_b, nvir_b = aom_b.shape
    mat_u_ms_a = chkf['mat/u_ms_a']
    mat_u_ms_b = chkf['mat/u_ms_b']

    prec = cg_prec_mix(chkf)

    def apply_prec(v):
        return prec * v
    
    prec_op = LinearOperator((nocc_a * nvir_a + nocc_b * nvir_b, nocc_a * nvir_a + nocc_b * nvir_b), matvec=apply_prec, dtype=np.float64)

    # define conjugate gradient method
    def matvec_ms_mix(x_1d):
        x_2d_a = x_1d[:nocc_a * nvir_a].reshape(nocc_a, nvir_a)
        x_2d_b = x_1d[nocc_a * nvir_a:].reshape(nocc_b, nvir_b)
        y_2d_a = np.zeros_like(x_2d_a)
        y_2d_b = np.zeros_like(x_2d_b)
        # mat_cp_aa * aom_a + mat_cp_ba * aom_b
        for i in range(nocc_a):
            for a in range(nvir_a):
                mat_cp_block = mat_cp_aa[:, :, i, a][:]
                y_2d_a[i, a] = np.einsum('jb,jb->', mat_cp_block, x_2d_a)
                mat_cp_block = mat_cp_ab[i, a, :, :][:]
                y_2d_a[i, a] += np.einsum('jb,jb->', mat_cp_block, x_2d_b)

        # mat_cp_bb * aom_b + mat_cp_ab * aom_a
        for i in range(nocc_b):
            for a in range(nvir_b):
                mat_cp_block = mat_cp_bb[:, :, i, a][:]
                y_2d_b[i, a] = np.einsum('jb,jb->', mat_cp_block, x_2d_b)
                mat_cp_block = mat_cp_ab[:, :, i, a][:]
                y_2d_b[i, a] += np.einsum('jb,jb->', mat_cp_block, x_2d_a)

        return np.concatenate((y_2d_a.ravel(), y_2d_b.ravel()))

    op = LinearOperator((nocc_a * nvir_a + nocc_b * nvir_b, nocc_a * nvir_a + nocc_b * nvir_b), matvec=matvec_ms_mix, dtype=np.float64)

    if rank == 0:
        print(f"Starting to solve open shell MU=S type CP-SCF equation:")
    comm.Barrier()

    for i in range(natm):
        if i % size != rank:
            continue
        print(f"  Rank {rank}: Atom {i+1} / {natm}")
        rhs_a = aom_a[i].astype(np.float64)
        rhs_b = aom_b[i].astype(np.float64)
        rhs = np.concatenate((rhs_a.ravel(), rhs_b.ravel()))

        sol, info = cg(op, rhs, M=prec_op, rtol=1e-7, atol=1e-10, maxiter=1000)

        if info > 0:
            print(f"    [!] Rank {rank}: Atom {i+1} CG not converged after {info} iter")
        if info < 0:
            print(f"    [!] Rank {rank}: Atom {i+1} CG failed (info={info})")
        
        mat_u_ms_a[i] = sol[:nocc_a * nvir_a].reshape(nocc_a, nvir_a)
        mat_u_ms_b[i] = sol[nocc_a * nvir_a:].reshape(nocc_b, nvir_b)
    comm.Barrier()
    chkf.close()

    return 0

def fukuimat(filename, degocc, degvir, nocc, nvir, spin):
    r'''
    Fukui matrix of the type: F_pp\sigma,ia\tau
    degocc, degvir: degeneracy of the occupied and virtual orbital of \sigma = \tau spin
    nocc, nvir: number of occupied and virtual orbital of \tau spin
    spin: aa, ab, ba, bb
    to do: averge the diagonal elements since the off-diagonal elements are already averaged in mat_u_mk
    '''
    chkf = h5py.File(filename, 'a')
    nmo = nocc + nvir
    arr = np.arange(nmo)
    mat_u = chkf[f'mat/u_mk_{spin}']
    # off-diagonal elements
    fmat = np.zeros((nmo, nmo, nmo))
    fmat[:, :nocc, nocc:] = -1 * 0.5 * mat_u[:]
    fmat += fmat.transpose(0,2,1)
    # diagonal elements
    if spin == 'aa' or spin == 'bb':
        for p in range(nmo):
            fmat[p, p, p] = 1

        for i in range(nocc-1, -1, -1):
            deg = degocc[i]
            if deg >= 2:
                count = int(deg) - 1
                start = max(i - count, 0)
                end = i + 1
                fmat[start:end, arr, arr] = np.mean(fmat[start:end, arr, arr], axis=0, keepdims=True)

        for i in range(nvir):
            deg = degvir[i]
            if deg >= 2:
                count = int(deg) - 1
                start = nocc + i
                end = min(nocc + i + count + 1, nocc + nvir)
                fmat[start:end, arr, arr] = np.mean(fmat[start:end, arr, arr], axis=0, keepdims=True)
    
    chkf[f'mat/fmat_{spin}'][:, :, :] = fmat
    chkf.close()
    return 0

def mat_fmat(filename):
    chkf = h5py.File(filename, 'a')
    nocc_a = chkf['scf/nocc_a'][()]
    nvir_a = chkf['scf/nvir_a'][()]
    degocc_a = chkf['scf/degocc_a'][:]
    degvir_a = chkf['scf/degvir_a'][:]
    fukuimat(filename, degocc_a, degvir_a, nocc_a, nvir_a, spin='aa')
    if chkf['scf/wfntyp'][()] == b'U':
        nocc_b = chkf['scf/nocc_b'][()]
        nvir_b = chkf['scf/nvir_b'][()]
        degocc_b = chkf['scf/degocc_b'][:]
        degvir_b = chkf['scf/degvir_b'][:]
        fukuimat(filename, None, None, nocc_b, nvir_b, spin='ab')
        fukuimat(filename, None, None, nocc_a, nvir_a, spin='ba')
        fukuimat(filename, degocc_b, degvir_b, nocc_b, nvir_b, spin='bb')

def mat_eri(filename):

    mol = lib.chkfile.load_mol(filename)
    bset = mol.ao_loc
    nshl = len(bset) - 1
    shl_blocks = np.array([(i0, j0) for i0 in range(nshl) 
                                    for j0 in range(nshl)], dtype=np.int32) 

    dataio.eri_create_raw(filename, mpi=True)

    chkf = h5py.File(filename, 'a', driver='mpio', comm=comm)

    for idx, (i0, j0) in enumerate(shl_blocks):
        if idx % size != rank:
            continue
        istart, iend = bset[i0], bset[i0+1]
        jstart, jend = bset[j0], bset[j0+1]
        chkf[f'mat/eri'][istart:iend, jstart:jend, :, :] = mol.intor('int2e', shls_slice=(i0, i0+1, j0, j0+1, 0, nshl, 0, nshl))
    comm.Barrier()
    chkf.close()

    if rank == 0:
        dataio.eri_compress_gzip(filename, mpi=False)
    comm.Barrier()
    return 0

def cdmft_kernel(filename, memlimt):
    '''
    Kernel to compute the coupled-perturbed, Fukui and Hardness matrices from CDMFT
    '''
    chkf = h5py.File(filename, 'a', driver='mpio', comm=comm)

    wfntyp = chkf['scf/wfntyp'][()] # b'R', b'U', b'RO'
    chkf.close()

    time1 = time.time()
    mat_eri(filename)
    time2 = time.time()
    if rank == 0:
        print(f"Total ERI computation time: {time2 - time1:.2f} seconds")
    comm.Barrier()

    time1 = time.time()
    ao2mo(filename, memlimit=memlimt)
    time2 = time.time()
    if rank == 0:
        print(f"Total AO to MO transformation time: {time2 - time1:.2f} seconds")
    comm.Barrier()

    dataio.mat_cp_create_raw(filename, mpi=True)
    time1 = time.time()
    mat_cp_add_jk(filename)
    mat_cp_add_epsilon(filename)
    time2 = time.time()
    if rank == 0:
        print(f"RPA CP matrix construction time: {time2 - time1:.2f} seconds")
    comm.Barrier()

    time1 = time.time()
    mat_cp_add_fxc(filename, memlimit=memlimt)
    time2 = time.time()
    if rank == 0:
        print(f"DFA CP matrix construction time: {time2 - time1:.2f} seconds")
        dataio.mat_cp_compress_gzip(filename, mpi=False)
    comm.Barrier()

    if rank == 0:
        dataio.mat_orbs_create_raw(filename, mpi=False)
        time1 = time.time()
        mat_orbs(filename)
        time2 = time.time()
        print(f"Orbital matrices construction time: {time2 - time1:.2f} seconds")
        dataio.mat_orbs_compress_gzip(filename, mpi=False)
        dataio.mat_aom_create_raw(filename, mpi=False)
        time1 = time.time()
        mat_aom(filename)
        time2 = time.time()
        print(f"Atomic overlap matrices construction time: {time2 - time1:.2f} seconds")
        dataio.mat_aom_compress_gzip(filename, mpi=False)
    comm.Barrier()

    dataio.mat_u_create_raw(filename, mpi=True)
    time1 = time.time()
    if wfntyp == b'U':
        mat_u_ms_mix(filename)
        mat_u_mk_mix(filename)
    else:
        mat_u_ms_pure(filename)
        mat_u_mk_pure(filename)
    time2 = time.time()
    if rank == 0:
        print(f"U matrix from CP-SCF equation solving time: {time2 - time1:.2f} seconds")
        dataio.mat_u_compress_gzip(filename, mpi=False)
    comm.Barrier()

    if rank == 0:
        dataio.fmat_create_raw(filename, mpi=False)
        time1 = time.time()
        mat_fmat(filename)
        time2 = time.time()
        print(f"Fukui matrix construction time: {time2 - time1:.2f} seconds")
        dataio.fmat_compress_gzip(filename, mpi=False)
        # mat_lrm(filename) # to be implemented

    comm.Barrier()

    return 0

def cdft_n0v2(fp, wfntyp):
    if wfntyp == b'R':
        uu = fp['mat/u_ms_a'][:]
        ss = fp['mat/aom_a'][:]
        ret_a = -4 * np.einsum('pij,qij->pq', uu, ss)
        ret_b = None
    elif wfntyp == b'U':
        uu = fp['mat/u_ms_a'][:]
        ss = fp['mat/aom_a'][:]
        ret_a = -2 * np.einsum('pij,qij->pq', uu, ss)
        uu = fp['mat/u_ms_b'][:]
        ss = fp['mat/aom_b'][:]
        ret_b = -2 * np.einsum('pij,qij->pq', uu, ss)
    elif wfntyp == b'RO':
        raise NotImplementedError('RO type wfn is not implemented yet!')
    else:
        raise TypeError('Unknown wfn type!')

    return ret_a, ret_b

def cdft_n1v1(fp, wfntyp):
    if wfntyp == b'R':
        # method 1: use u_ms
        # uu = fp['mat/u_ms_a'][:]
        # kk = fp['mat/fukui_aa'][:]
        # ss = fp['mat/ffaom_a'][:]
        # ret_a = ss - np.einsum('pij,kij->pk', uu, kk)

        # method 2: use u_mk
        uu = fp['mat/u_mk_aa'][:]
        ss = fp['mat/aom_a'][:]
        ff = fp['mat/ffaom_a'][:]
        ret_a = ff - np.einsum('pij,kij->kp', uu, ss)
        ret_b = None
    elif wfntyp == b'U':
        # # method 1: use u_ms
        # # alpha spin fukui
        # uu = fp['mat/u_ms_a'][:]
        # ss = fp['mat/ffaom_a'][:]
        # kk = fp['mat/fukui_aa'][:]
        # ret_a = ss - np.einsum('pij,kij->pk', uu, kk)
        # uu = fp['mat/u_ms_b'][:]
        # kk = fp['mat/fukui_ab'][:]
        # ret_a -= np.einsum('pij,kij->pk', uu, kk)
        # # beta spin fukui
        # uu = fp['mat/u_ms_b'][:]
        # ss = fp['mat/ffaom_b'][:]
        # kk = fp['mat/fukui_bb'][:]
        # ret_b = ss - np.einsum('pij,kij->pk', uu, kk)
        # uu = fp['mat/u_ms_a'][:]
        # kk = fp['mat/fukui_ba'][:]
        # ret_b -= np.einsum('pij,kij->pk', uu, kk)

        # method 2: use u_mk
        # alpha spin fukui
        ff = fp['mat/ffaom_a'][:]
        uu = fp['mat/u_mk_aa'][:]
        ss = fp['mat/aom_a'][:]
        ret_a = ff - np.einsum('pij,kij->kp', uu, ss)
        uu = fp['mat/u_mk_ab'][:]
        ss = fp['mat/aom_b'][:]
        ret_a -= np.einsum('pij,kij->kp', uu, ss)
        # beta spin fukui
        ff = fp['mat/ffaom_b'][:]
        uu = fp['mat/u_mk_bb'][:]
        ss = fp['mat/aom_b'][:]
        ret_b = ff - np.einsum('pij,kij->kp', uu, ss)
        uu = fp['mat/u_mk_ba'][:]
        ss = fp['mat/aom_a'][:]
        ret_b -= np.einsum('pij,kij->kp', uu, ss)

    elif wfntyp == b'RO':
        raise NotImplementedError('RO type wfn is not implemented yet!')
    else:
        raise TypeError('Unknown wfn type!')

    return ret_a, ret_b

def cdft_n2v0(fp, wfntyp):
    if wfntyp == b'R':
        f4 = fp['mat/eta_4f_aa'][:]
        uu = fp['mat/u_mk_aa'][:]
        fe = fp['mat/eta_aa'][:]
        ret_aa = f4 - np.einsum('pij,qij->pq', uu, fe)
        if 'dfa_exx' in fp['scf']:
            uu = fp['mat/fmat_aa'][:]
            fe = fp['mat/eta_xx_aa'][:]
            ret_aa -= fp['scf/dfa_exx'] * np.einsum('pij,qij->pq', uu, fe)
        ret_ab = ret_ba = ret_bb = None
    elif wfntyp == b'U':
        # alpha-alpha spin hardness
        f4 = fp['mat/eta_4f_aa'][:]
        uu = fp['mat/u_mk_aa'][:]
        fe = fp['mat/eta_aa'][:]
        ret_aa = f4 - np.einsum('pij,qij->pq', uu, fe)
        uu = fp['mat/u_mk_ab'][:]
        fe = fp['mat/eta_ab'][:]
        ret_aa -= np.einsum('pij,qij->pq', uu, fe)
        # alpha-beta spin hardness
        f4 = fp['mat/eta_4f_ab'][:]
        uu = fp['mat/u_mk_aa'][:]
        fe = fp['mat/eta_ba'][:]
        ret_ab = f4 - np.einsum('pij,qij->pq', uu, fe)
        uu = fp['mat/u_mk_ab'][:]
        fe = fp['mat/eta_bb'][:]
        ret_ab -= np.einsum('pij,qij->pq', uu, fe)
        # beta-alpha spin hardness
        f4 = fp['mat/eta_4f_ba'][:]
        uu = fp['mat/u_mk_ba'][:]
        fe = fp['mat/eta_aa'][:]
        ret_ba = f4 - np.einsum('pij,qij->pq', uu, fe)
        uu = fp['mat/u_mk_bb'][:]
        fe = fp['mat/eta_ab'][:]
        ret_ba -= np.einsum('pij,qij->pq', uu, fe)
        # beta-beta spin hardness
        f4 = fp['mat/eta_4f_bb'][:]
        uu = fp['mat/u_mk_ba'][:]
        fe = fp['mat/eta_ba'][:]
        ret_bb = f4 - np.einsum('pij,qij->pq', uu, fe)
        uu = fp['mat/u_mk_bb'][:]
        fe = fp['mat/eta_bb'][:]
        ret_bb -= np.einsum('pij,qij->pq', uu, fe)
        if 'dfa_exx' in fp['scf']:
            # alpha-alpha spin
            uu = fp['mat/fmat_aa'][:]
            fe = fp['mat/eta_xx_aa'][:]
            ret_aa -= fp['scf/dfa_exx'] * np.einsum('pij,qij->pq', uu, fe)
            # beta-beta spin
            uu = fp['mat/fmat_bb'][:]
            fe = fp['mat/eta_xx_bb'][:]
            ret_bb -= fp['scf/dfa_exx'] * np.einsum('pij,qij->pq', uu, fe)

    elif wfntyp == b'RO':
        raise NotImplementedError('RO type wfn is not implemented yet!')
    else:
        raise TypeError('Unknown wfn type!')

    return ret_aa, ret_ab, ret_ba, ret_bb

def cdft_kernel(filename):
    '''
    Kernel function to evaluate CDFT response functions
    '''
    if rank == 0:
        dataio.cdft_create_compress(filename, mpi=False)
        chkf = h5py.File(filename, 'a')

        lrf_a, lrf_b = cdft_n0v2(chkf, chkf['scf/wfntyp'][()])
        ff_a, ff_b = cdft_n1v1(chkf, chkf['scf/wfntyp'][()])
        eta_aa, eta_ab, eta_ba, eta_bb = cdft_n2v0(chkf, chkf['scf/wfntyp'][()])
        chkf['cdft/lrf_a'][:, :] = lrf_a
        chkf['cdft/ff_a'][:, :] = ff_a
        chkf['cdft/eta_aa'][:, :] = eta_aa
        if chkf['scf/wfntyp'][()] == b'U':
            chkf['cdft/lrf_b'][:, :] = lrf_b
            chkf['cdft/ff_b'][:, :] = ff_b
            chkf['cdft/eta_ab'][:, :] = eta_ab
            chkf['cdft/eta_ba'][:, :] = eta_ba
            chkf['cdft/eta_bb'][:, :] = eta_bb

        chkf.close()
    comm.Barrier()

    return 0

def eval_acdft(filename, memlimt=512): # dfa = exchange, correlation, dft_type, alpha

    comm.Barrier()
    
    if rank == 0:
        print("Starting to compute CDMFT matrices...")
    comm.Barrier()

    cdmft_kernel(filename, memlimt)

    cdft_kernel(filename)

    if rank == 0:
        print("Normal termination of CDFT evaluation.")

    return 0


