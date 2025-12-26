import h5py
import time
from mpi4py import MPI
import numpy as np
from pyscf import scf,gto,dft
from scipy.sparse.linalg import LinearOperator, cg, cgs, gmres
# from scipy.linalg import pinv
# from numba import njit, prange
import pylibxc
import aim

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

def check_wfn_type(mf):
    moocc = mf.mo_occ
    if moocc.ndim == 2:
        return "U"
    elif np.any(moocc == 1):
        return "RO"
    else:
        return "R"

def get_degeneracy(moene, nocc, nvir, th=1e-4):
    degocc = np.zeros(nocc)
    degvir = np.zeros(nvir)
    # degeneracy occupied
    for i in range(0 , nocc):
        dd = 0
        for j in range(nocc - i):
            if abs(moene[nocc - 1 - i] - moene[nocc - 1 - i - j]) < th:
                dd += 1
            else:
                break
        degocc[nocc - 1 - i] = dd
    # degeneracy virtual
    for i in range(nocc, nocc + nvir):
        dd = 1
        for j in range(i + 1, nocc + nvir):
            if abs(moene[i] - moene[j]) < th:
                dd += 1
            else:
                break
        degvir[i - nocc] = dd
    # sort degeneracy occupied
    for i in range(nocc - 1, -1, -1):
        val = degocc[i]
        if val >= 2:
            count = int(val) - 1
            start = max(i - count, 0)
            degocc[start:i] = 0.0
    # sort degeneracy virtual
    for i in range(nvir):
        val = degvir[i]
        if val >= 2:
            count = int(val) - 1
            end = min(i + count + 1, nvir)
            degvir[i + 1:end] = 0.0
    return degocc, degvir

def get_degeneracy_f(moene, nocc, nmo, th = 1e-4):
    deghomo = 0
    deglumo = 0
    for i in np.flip(np.arange(nocc)):
        if abs(moene[i] - moene[nocc - 1]) < th:
            deghomo += 1
        else:
            break
    for i in np.arange(nmo)[nocc:]:
        if abs(moene[i] - moene[nocc]) < th:
            deglumo += 1
        else:
            break
    return deghomo, deglumo

def eval_fxc_pyscf(mf, exchange, correlation, dfa_type, spin='unpolarized'):

    if dfa_type == 'LDA':
        level = 0
    elif dfa_type == 'GGA':
        level = 1
    elif dfa_type == 'mGGA':
        level = 2
        raise NotImplementedError('mGGA functional is not implemented yet!')

    aoval = dft.numint.eval_ao(mf.mol, mf.grids.coords, deriv=level)

    if spin == 'unpolarized':
        rho = dft.numint.eval_rho(mf.mol, aoval, mf.make_rdm1(), xctype=dfa_type)
        fxc = dft.libxc.eval_xc(exchange, rho, spin=0, deriv=2)
        if correlation is not None:
            fxc += dft.libxc.eval_xc(correlation, rho, spin=0, deriv=2)

    if spin == 'polarized':
        rho_a = dft.numint.eval_rho(mf.mol, aoval, mf.make_rdm1()[0], xctype=dfa_type)
        rho_b = dft.numint.eval_rho(mf.mol, aoval, mf.make_rdm1()[1], xctype=dfa_type)
        rho = np.array([rho_a, rho_b])
        fxc = dft.libxc.eval_xc(exchange, rho, spin=1, deriv=2)
        if correlation is not None:
            fxc += dft.libxc.eval_xc(correlation, rho, spin=1, deriv=2)

    return fxc[2][0] # (spin, v2rho2)

def eval_fxc(mf, exchange, correlation, dfa_type, spin='unpolarized'):
    '''
    SOMETHING IS WRONG WITH SPINPOLARIZATION!
    '''

    if dfa_type == 'LDA':
        level = 0
    elif dfa_type == 'GGA':
        level = 1
    elif dfa_type == 'mGGA':
        level = 2
        raise NotImplementedError('mGGA functional is not implemented yet!')

    dm = mf.make_rdm1()
    coords = mf.grids.coords
    inp = {}
    if spin == 'unpolarized':
        aoval = dft.numint.eval_ao(mf.mol, coords, deriv=level)
        rho = dft.numint.eval_rho(mf.mol, aoval, dm, xctype=dfa_type)
        if dfa_type == 'LDA':
            inp['rho'] = rho
        if dfa_type == 'GGA':
            inp['rho'] = rho[0]
            inp['sigma'] = rho[1,:]**2 + rho[2,:]**2 + rho[3,:]**2

    if spin == 'polarized':
        aoval = dft.numint.eval_ao(mf.mol, coords, deriv=level)
        rho_a = dft.numint.eval_rho(mf.mol, aoval, dm[0], xctype=dfa_type)
        rho_b = dft.numint.eval_rho(mf.mol, aoval, dm[1], xctype=dfa_type)
        if dfa_type == 'LDA':
            inp['rho'] = np.concatenate((rho_a, rho_b))
        if dfa_type == 'GGA':
            sigma_aa = rho_a[1]**2 + rho_a[2]**2 + rho_a[3]**2
            sigma_ab = rho_a[1]*rho_b[1] + rho_a[2]*rho_b[2] + rho_a[3]*rho_b[3]
            sigma_bb = rho_b[1]**2 + rho_b[2]**2 + rho_b[3]**2
            inp["rho"] = np.concatenate((rho_a[0], rho_b[0]))
            inp["sigma"] = np.concatenate((sigma_aa, sigma_ab, sigma_bb))

    func = pylibxc.LibXCFunctional(exchange, spin)
    ret = func.compute(inp, do_exc=False, do_vxc=True, do_fxc=True, do_kxc=False, do_lxc=False)
    fxc = ret['v2rho2'].flatten()
    if correlation is not None:
        func = pylibxc.LibXCFunctional(correlation, spin)
        ret = func.compute(inp, do_exc=False, do_vxc=True, do_fxc=True, do_kxc=False, do_lxc=False)
        fxc += ret['v2rho2'].flatten()
    fxc = fxc  # (spin, v2rho2)

    return fxc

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

def mat_aom(erifile):
    chkf = h5py.File(erifile, 'a')
    natom = chkf['natom'][()]
    weights = chkf['weights'][:]
    wgt = chkf['wgt'][:, :]
    aoval = chkf['aoval'][:, :]
    nocc_a = chkf['nocc_a'][()]
    nvir_a = chkf['nvir_a'][()]
    mocoef_a = chkf['mocoef_a'][:, :]
    degocc_a = chkf['degocc_a'][:]
    degvir_a = chkf['degvir_a'][:]
    aom, ffaom = atomovlp(natom, nocc_a, nvir_a, np.dot(aoval, mocoef_a), weights, wgt, degocc_a, degvir_a)
    chkf['aom_a'][:, :, :] = aom
    chkf['ffaom_a'][:, :] = ffaom
    if chkf['wfntyp'][()] == b'U':
        nocc_b = chkf['nocc_b'][()]
        nvir_b = chkf['nvir_b'][()]
        mocoef_b = chkf['mocoef_b'][:, :]
        degocc_b = chkf['degocc_b'][:]
        degvir_b = chkf['degvir_b'][:]
        aom, ffaom = atomovlp(natom, nocc_b, nvir_b, np.dot(aoval, mocoef_b), weights, wgt, degocc_b, degvir_b)
        chkf['aom_b'][:, :, :] = aom
        chkf['ffaom_b'][:, :] = ffaom

    chkf.close()
    return 0

def ao2mo_mpi(erifile, mocoef_a, mocoef_b, batch_mo, batch_ao, stype):

    chkf = h5py.File(erifile, 'a', driver="mpio", comm=comm)

    assert mocoef_a.shape == mocoef_b.shape
    nao, nmo = mocoef_a.shape

    ijkl = chkf["eri"]
    pqrs = chkf[f'pqrs_{stype}']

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

def ao2mo(erifile, memlimit):
    chkf = h5py.File(erifile, 'a', driver='mpio', comm=comm)
    mocoef_a = chkf['mocoef_a'][:, :]
    nmo = mocoef_a.shape[1]
    if chkf['wfntyp'][()] == b'U':
        mocoef_b = chkf['mocoef_b'][:, :]
    else:
        mocoef_b = None
    chkf.close()

    moao = int(0.8 * memlimit * 1024 * 1024 / 8 / nmo / nmo / 2)
    batch_mo = min(int(np.sqrt(moao * 6 / 4)), nmo)
    batch_ao = min(int(np.sqrt(moao * 4 / 6)), nmo)
    if rank == 0:
        print(f"  Using batch_mo = {batch_mo} / {nmo}, batch_ao = {batch_ao} / {nmo}, product = {batch_mo * batch_ao} / {moao}")
    comm.Barrier()

    ao2mo_mpi(erifile, mocoef_a, mocoef_a, batch_mo, batch_ao, stype='aa')
    if mocoef_b is not None:
        ao2mo_mpi(erifile, mocoef_a, mocoef_b, batch_mo, batch_ao, stype='ab')
        ao2mo_mpi(erifile, mocoef_b, mocoef_b, batch_mo, batch_ao, stype='bb')
    return 0

def mat_cp_add_jk(erifile):
    # Open file
    chkf = h5py.File(erifile, 'a')
    alpha = chkf['dfa_xx'][()]
    nocc_a = chkf['nocc_a'][()]
    nvir_a = chkf['nvir_a'][()]
    if chkf['wfntyp'][()] == b'U':
        nocc_b = chkf['nocc_b'][()]
        nvir_b = chkf['nvir_b'][()]
    else:
        nocc_b = None
        nvir_b = None

    if nocc_b is not None and nvir_b is not None:
        coef = 2
    else:
        coef = 4
    
    nmo = nocc_a + nvir_a

    batch_size = 10

    # Add J, K for alpha spin
    pqrs_aa = chkf['pqrs_aa']
    mat_cp_aa_full = chkf['eri_buf']
    mat_cp_aa_full[...] = 0.0
    for i_start in range(0, nmo, batch_size):
        i_end = min(nmo, i_start + batch_size)
        slab = pqrs_aa[i_start:i_end, :, :, :][...]
        mat_cp_aa_full[i_start:i_end, :, :, :] = coef * slab - alpha * slab.transpose(0,3,2,1) - alpha * slab.transpose(0,2,1,3)
    # truncate pqrs to iajb
    mat_cp_aa = chkf['mat_cp_aa']
    mat_cp_aa[...] = 0.0
    for i_start in range(0, nocc_a, batch_size):
        i_end = min(nocc_a, i_start + batch_size)
        mat_cp_aa[i_start:i_end, :, :, :] = mat_cp_aa_full[i_start:i_end, nocc_a:, :nocc_a, nocc_a:][...]
    if nocc_b is not None and nvir_b is not None:
        # Add J for mix spin
        pqrs_ab = chkf['pqrs_ab']
        mat_cp_ab_full = chkf['eri_buf']
        for i_start in range(0, nmo, batch_size):
            i_end = min(nmo, i_start + batch_size)
            slab = pqrs_ab[i_start:i_end, :, :, :][...]
            mat_cp_ab_full[i_start:i_end, :, :, :] = 2 * slab
        # truncate pqrs to iajb
        mat_cp_ab = chkf['mat_cp_ab']
        for i_start in range(0, nocc_a, batch_size):
            i_end = min(nocc_a, i_start + batch_size)
            mat_cp_ab[i_start:i_end, :, :, :] = mat_cp_ab_full[i_start:i_end, nocc_a:, :nocc_b, nocc_b:][...]
        # Add J, K for beta spin
        pqrs_bb = chkf['pqrs_bb']
        mat_cp_bb_full = chkf['eri_buf']
        mat_cp_bb_full[...] = 0.0
        for i_start in range(0, nmo, batch_size):
            i_end = min(nmo, i_start + batch_size)
            slab = pqrs_bb[i_start:i_end, :, :, :][...]
            mat_cp_bb_full[i_start:i_end, :, :, :] = 2 * slab - alpha * slab.transpose(0,3,2,1) - alpha * slab.transpose(0,2,1,3)
        # truncate pqrs to iajb
        mat_cp_bb = chkf['mat_cp_bb']
        for i_start in range(0, nocc_b, batch_size):
            i_end = min(nocc_b, i_start + batch_size)
            mat_cp_bb[i_start:i_end, :, :, :] = mat_cp_bb_full[i_start:i_end, nocc_b:, :nocc_b, nocc_b:][...]

    chkf.close()
    return 0

def mat_cp_add_epsilon(erifile):
    # Open file
    chkf = h5py.File(erifile, 'a')
    nocc_a = chkf['nocc_a'][()]
    nvir_a = chkf['nvir_a'][()]
    moene_a = chkf['moene_a'][:]
    if chkf['wfntyp'][()] == b'U':
        nocc_b = chkf['nocc_b'][()]
        nvir_b = chkf['nvir_b'][()]
        moene_b = chkf['moene_b'][:]
    else:
        nocc_b = None
        nvir_b = None
        moene_b = None

    # Add energy difference to alpha spin
    mat_cp_aa = chkf['mat_cp_aa']
    for i in range(nocc_a):
        for a in range(nvir_a):
            tmp = mat_cp_aa[i, a, i, a]
            mat_cp_aa[i, a, i, a] = tmp + moene_a[nocc_a + a] - moene_a[i]
    # Add energy difference to beta spin
    if moene_b is not None:
        mat_cp_bb = chkf['mat_cp_bb']
        for i in range(nocc_b):
            for a in range(nvir_b):
                tmp = mat_cp_bb[i, a, i, a]
                mat_cp_bb[i, a, i, a] = tmp + moene_b[nocc_b + a] - moene_b[i]

    chkf.close()
    return 0

def add_fxc_aa(erifile, moval, fxc, weights, nocc, batch, spin='aa'):
    if spin not in ('aa', 'bb'):
        raise ValueError("spin must be 'aa' or 'bb'")

    chkf = h5py.File(erifile, 'a', driver='mpio', comm=comm)

    if 'mat_cp_ab'in chkf:
        coef = 2
    else:
        coef = 4

    mat_cp = chkf[f'mat_cp_{spin}']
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

def add_fxc_ab(erifile, moval_a, moval_b, fxc, weights, nocc_a, nocc_b, batch):
    chkf = h5py.File(erifile, 'a', driver='mpio', comm=comm)

    mat_cp = chkf['mat_cp_ab']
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

def mat_cp_add_fxc(erifile, memlimit):
    chkf = h5py.File(erifile, 'a', driver='mpio', comm=comm)
    nocc_a = chkf['nocc_a'][()]
    mocoef_a = chkf['mocoef_a'][:, :]
    nmo = mocoef_a.shape[1]
    aoval = chkf['aoval'][:, :]
    weights = chkf['weights'][:]
    if chkf['wfntyp'][()] == b'U':
        nocc_b = chkf['nocc_b'][()]
        mocoef_b = chkf['mocoef_b'][:, :]
        fxc = chkf['dfa_fxc'][:, :]
    else:
        nocc_b = None
        mocoef_b = None
        fxc = chkf['dfa_fxc'][:]
    chkf.close()

    batch_max = int(np.sqrt(0.8 * memlimit * 1024 * 1024 / 8 / nmo / nmo / 2))
    batch_idl = nocc_a // size
    batch_size = min(batch_max, batch_idl)
    if rank == 0:
        print(f"  Using batch_size = {batch_size} / {nocc_a}")

    moval_a = np.dot(aoval, mocoef_a)
    moval_b = None
    if mocoef_b is not None:
        moval_b = np.dot(aoval, mocoef_b)

    if moval_b is not None and nocc_b is not None:
        add_fxc_aa(erifile, moval_a, fxc[:,0], weights, nocc_a, batch_size, spin='aa')
        add_fxc_ab(erifile, moval_a, moval_b, fxc[:,1], weights, nocc_a, nocc_b, batch_size)
        add_fxc_aa(erifile, moval_b, fxc[:,2], weights, nocc_b, batch_size, spin='bb')
    else:
        add_fxc_aa(erifile, moval_a, fxc, weights, nocc_a, batch_size, spin='aa')

    return 0

def mat_orbs_add_fxc_aa(erifile, fxc, aoval, mocoef, weights, spin='aa'):
    if spin not in ('aa', 'bb'):
        raise ValueError("spin must be 'aa' or 'bb'")

    chkf = h5py.File(erifile, 'a')

    if 'mat_fukui_ab'in chkf:
        coef = 2
    else:
        coef = 4

    moval = np.dot(aoval, mocoef)

    mat_fukui = chkf[f'mat_fukui_{spin}']
    mat_eta = chkf[f'mat_eta_{spin}']
    mat_eta_4f = chkf[f'mat_eta_4f_{spin}']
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

def mat_orbs_add_fxc_ab(erifile, fxc, aoval, mocoef_a, mocoef_b, nocc_a, nocc_b, weights, spin='ab'):

    chkf = h5py.File(erifile, 'a')

    moval_a = np.dot(aoval, mocoef_a)
    moval_b = np.dot(aoval, mocoef_b)

    mat_fukui = chkf[f'mat_fukui_{spin}']
    mat_eta = chkf[f'mat_eta_{spin}']
    mat_eta_4f = chkf[f'mat_eta_4f_{spin}']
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

def mat_orbs_deg_avg(erifile, degocc_a, degvir_a, degocc_b, degvir_b, nocc_a, nvir_a, nocc_b, nvir_b):

    chkf = h5py.File(erifile, 'a')

    mat_fukui_aa = chkf['mat_fukui_aa']
    mat_eta_aa = chkf['mat_eta_aa']
    mat_eta_xx_aa = chkf['mat_eta_xx_aa']
    mat_eta_4f_aa = chkf['mat_eta_4f_aa']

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
        mat_fukui_ab = chkf['mat_fukui_ab']  
        mat_eta_ab = chkf['mat_eta_ab']      
        mat_fukui_ba = chkf['mat_fukui_ba']  
        mat_eta_ba = chkf['mat_eta_ba']      
        mat_fukui_bb = chkf['mat_fukui_bb']  
        mat_eta_bb = chkf['mat_eta_bb']      
        mat_eta_xx_bb = chkf['mat_eta_xx_bb']
        mat_eta_4f_ab = chkf['mat_eta_4f_ab']
        mat_eta_4f_ba = chkf['mat_eta_4f_ba']
        mat_eta_4f_bb = chkf['mat_eta_4f_bb']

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

def mat_orbs(erifile):

    chkf = h5py.File(erifile, 'a')
    alpha = chkf['dfa_xx'][()]
    aoval = chkf['aoval'][:, :]
    weights = chkf['weights'][:]
    nocc_a = chkf['nocc_a'][()]
    nvir_a = chkf['nvir_a'][()]
    mocoef_a = chkf['mocoef_a'][:, :]
    degocc_a = chkf['degocc_a'][:]
    degvir_a = chkf['degvir_a'][:]
    if chkf['wfntyp'][()] == b'U':
        nocc_b = chkf['nocc_b'][()]
        nvir_b = chkf['nvir_b'][()]
        mocoef_b = chkf['mocoef_b'][:, :]
        degocc_b = chkf['degocc_b'][:]
        degvir_b = chkf['degvir_b'][:]
        fxc = chkf['dfa_fxc'][:, :]
    else:
        nocc_b = None
        nvir_b = None
        mocoef_b = None
        degocc_b = None
        degvir_b = None
        fxc = chkf['dfa_fxc'][:]

    nmo = nocc_a + nvir_a
    if 'pqrs_ab'in chkf:
        coef = 2
    else:
        coef = 4

    # aa: (fa,fa|ia,aa) (fa,fa|ga,ga)
    pqrs_aa = chkf['pqrs_aa']
    mat_fukui_aa = chkf['mat_fukui_aa']
    mat_eta_aa = chkf['mat_eta_aa']
    mat_eta_4f_aa = chkf['mat_eta_4f_aa']
    mat_eta_xx_aa = chkf['mat_eta_xx_aa']
    for i in range(nmo):
        mat_fukui_aa[i] = coef * pqrs_aa[i, i, :nocc_a, nocc_a:] - 2 * alpha * pqrs_aa[i, :nocc_a, i, nocc_a:]
        mat_eta_aa[i] = pqrs_aa[i, i, :nocc_a, nocc_a:]
        mat_eta_xx_aa[i] = pqrs_aa[i, :, i, :]
        for j in range(nmo):
            mat_eta_4f_aa[i, j] = pqrs_aa[i, i, j, j] 
    
    if nocc_b is not None and nvir_b is not None:
        pqrs_ab = chkf['pqrs_ab']
        pqrs_bb = chkf['pqrs_bb']
        # ab: (fa,fa|ib,ab) (fa,fa|gb,gb)
        mat_fukui_ab = chkf['mat_fukui_ab']
        mat_eta_ab = chkf['mat_eta_ab']
        mat_eta_4f_ab = chkf['mat_eta_4f_ab']
        for i in range(nmo):
            mat_fukui_ab[i, :, :] = 2 * pqrs_ab[i, i, :nocc_b, nocc_b:]
            mat_eta_ab[i, :, :] = pqrs_ab[i, i, :nocc_b, nocc_b:]
            for j in range(nmo):
                mat_eta_4f_ab[i, j] = pqrs_ab[i, i, j, j]
        # ba: (fb,fb|ia,aa) (fb,fb|ga,ga)
        mat_fukui_ba = chkf['mat_fukui_ba']
        mat_eta_ba = chkf['mat_eta_ba']
        mat_eta_4f_ba = chkf['mat_eta_4f_ba']
        for i in range(nmo):
            mat_fukui_ba[i] = 2 * pqrs_ab[:nocc_a, nocc_a:, i, i]
            mat_eta_ba[i] = pqrs_ab[:nocc_a, nocc_a:, i, i]
            for j in range(nmo):
                mat_eta_4f_ba[i, j] = pqrs_ab[j, j, i, i]
        # bb: (fb,fb|ib,ab) (fb,fb|gb,gb)
        mat_fukui_bb = chkf['mat_fukui_bb']
        mat_eta_bb = chkf['mat_eta_bb']
        mat_eta_4f_bb = chkf['mat_eta_4f_bb']
        mat_eta_xx_bb = chkf['mat_eta_xx_bb']
        for i in range(nmo):
            mat_fukui_bb[i] = 2 * pqrs_bb[i, i, :nocc_b, nocc_b:] - 2 * alpha * pqrs_bb[i, :nocc_b, nocc_b:, i]
            mat_eta_bb[i] = pqrs_bb[i, i, :nocc_b, nocc_b:]
            mat_eta_xx_bb[i] = pqrs_bb[i, :, i, :]
            for j in range(nmo):
                mat_eta_4f_bb[i, j] = pqrs_bb[i, i, j, j]

    chkf.close()

    # add fxc to orbital matrices
    if mocoef_b is not None and nocc_b is not None:
        mat_orbs_add_fxc_aa(erifile, fxc[:,0], aoval, mocoef_a, weights, spin='aa')
        mat_orbs_add_fxc_ab(erifile, fxc[:,1], aoval, mocoef_a, mocoef_b, nocc_a, nocc_b, weights, spin='ab')
        mat_orbs_add_fxc_ab(erifile, fxc[:,1], aoval, mocoef_a, mocoef_b, nocc_a, nocc_b, weights, spin='ba')
        mat_orbs_add_fxc_aa(erifile, fxc[:,2], aoval, mocoef_a, weights, spin='bb')
    else:
        mat_orbs_add_fxc_aa(erifile, fxc, aoval, mocoef_a, weights, spin='aa')

    # average the degeneracy 
    mat_orbs_deg_avg(erifile, degocc_a, degvir_a, degocc_b, degvir_b, nocc_a, nvir_a, nocc_b, nvir_b)

    return 0

def mat_u_mk_pure(erifile):
    chkf = h5py.File(erifile, 'a', driver='mpio', comm=comm)
    mat_cp = chkf['mat_cp_aa']
    mat_fukui = chkf['mat_fukui_aa']
    nmo, nocc, nvir = mat_fukui.shape
    mat_u_mk_aa = chkf['mat_u_mk_aa']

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
        print(f"Starting to solve close shell U=MK type CP-SCF equation:")
    comm.Barrier()

    for i in range(nmo):
        if i % size != rank:
            continue
        print(f"  Rank {rank}: Orbital {i+1} / {nmo}")
        rhs = mat_fukui[i].astype(np.float64).ravel()

        sol, info = cg(op, rhs, atol=1e-8, maxiter=800)
        
        if info > 0:
            print(f"    [!] Rank {rank}: Orbital {i+1} CG not converged after {info} iter")
        if info < 0:
            print(f"    [!] Rank {rank}: Orbital {i+1} CG failed (info={info})")
            
        mat_u_mk_aa[i] = sol.reshape(nocc, nvir)
    
    comm.Barrier()
    chkf.close()
    return 0

def mat_u_mk_mix(erifile):
    chkf = h5py.File(erifile, 'a', driver='mpio', comm=comm)
    mat_cp_aa = chkf['mat_cp_aa']
    mat_cp_ab = chkf['mat_cp_ab']
    mat_cp_bb = chkf['mat_cp_bb']
    mat_fukui_aa = chkf['mat_fukui_aa']
    mat_fukui_ab = chkf['mat_fukui_ab']
    mat_fukui_ba = chkf['mat_fukui_ba']
    mat_fukui_bb = chkf['mat_fukui_bb']
    nmo, nocc_a, nvir_a = mat_fukui_aa.shape
    nmo, nocc_b, nvir_b = mat_fukui_bb.shape
    # first iter-solver
    mat_u_mk_aa = chkf['mat_u_mk_aa']
    mat_u_mk_ab = chkf['mat_u_mk_ab']
    # second iter-solver
    mat_u_mk_ba = chkf['mat_u_mk_ba']
    mat_u_mk_bb = chkf['mat_u_mk_bb']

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
        print(f"Starting to solve open shell U=MK type CP-SCF equation:")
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

        sol1, info1 = cg(op, rhs1, atol=1e-8, maxiter=1000) # cg, cgs, gmres
        sol2, info2 = cg(op, rhs2, atol=1e-8, maxiter=1000) # cg, cgs, gmres

        if info1 > 0:
            print(f"    [!] Rank {rank}: Orbtial {i+1} CG not converged for alpha spin after {info1} iter")
        if info2 > 0:
            print(f"    [!] Rank {rank}: Orbtial {i+1} CG not converged for beta spin after {info1} iter")
        if info1 < 0:
            print(f"    [!] Rank {rank}: Orbtial {i+1} CG failed for alpha spin (info={info1})")
        if info2 < 0:
            print(f"    [!] Rank {rank}: Orbtial {i+1} CG failed for beta spin (info={info1})")
        
        mat_u_mk_aa[i] = sol1[:nocc_a * nvir_a].reshape(nocc_a, nvir_a)
        mat_u_mk_ab[i] = sol1[nocc_a * nvir_a:].reshape(nocc_b, nvir_b)
        mat_u_mk_ba[i] = sol2[:nocc_a * nvir_a].reshape(nocc_a, nvir_a)
        mat_u_mk_bb[i] = sol2[nocc_a * nvir_a:].reshape(nocc_b, nvir_b)

    comm.Barrier()
    chkf.close()
    return 0

def mat_u_ms_pure(erifile):
    chkf = h5py.File(erifile, 'a', driver='mpio', comm=comm)
    mat_cp = chkf['mat_cp_aa']
    aom = chkf['aom_a']
    natm, nocc, nvir = aom.shape
    mat_u_ms_a = chkf['mat_u_ms_a']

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
        print(f"Starting to solve close shell U=MS type CP-SCF equation:")
    comm.Barrier()

    for i in range(natm):
        if i % size != rank:
            continue
        print(f"  Rank {rank}: Atom {i+1} / {natm}")
        rhs = aom[i].astype(np.float64).ravel()

        sol, info = cg(op, rhs, atol=1e-8, maxiter=1000)
        
        if info > 0:
            print(f"    [!] Rank {rank}: Atom {i+1} CG not converged after {info} iter")
        if info < 0:
            print(f"    [!] Rank {rank}: Atom {i+1} CG failed (info={info})")
            
        mat_u_ms_a[i] = sol.reshape(nocc, nvir)
    comm.Barrier()
    chkf.close()
    return 0

def mat_u_ms_mix(erifile):
    chkf = h5py.File(erifile, 'a', driver='mpio', comm=comm)
    mat_cp_aa = chkf['mat_cp_aa']
    mat_cp_ab = chkf['mat_cp_ab']
    mat_cp_bb = chkf['mat_cp_bb']
    aom_a = chkf['aom_a']
    aom_b = chkf['aom_b']
    natm, nocc_a, nvir_a = aom_a.shape
    natm, nocc_b, nvir_b = aom_b.shape
    mat_u_ms_a = chkf['mat_u_ms_a']
    mat_u_ms_b = chkf['mat_u_ms_b']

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
        print(f"Starting to solve open shell U=MS type CP-SCF equation:")
    comm.Barrier()

    for i in range(natm):
        if i % size != rank:
            continue
        print(f"  Rank {rank}: Atom {i+1} / {natm}")
        rhs_a = aom_a[i].astype(np.float64)
        rhs_b = aom_b[i].astype(np.float64)
        rhs = np.concatenate((rhs_a.ravel(), rhs_b.ravel()))

        sol, info = cg(op, rhs, atol=1e-8, maxiter=1000) # cg, cgs, gmres

        if info > 0:
            print(f"    [!] Rank {rank}: Atom {i+1} CG not converged after {info} iter")
        if info < 0:
            print(f"    [!] Rank {rank}: Atom {i+1} CG failed (info={info})")
        
        mat_u_ms_a[i] = sol[:nocc_a * nvir_a].reshape(nocc_a, nvir_a)
        mat_u_ms_b[i] = sol[nocc_a * nvir_a:].reshape(nocc_b, nvir_b)
    comm.Barrier()
    chkf.close()

    return 0

def fukuimat(erifile, degocc, degvir, nocc, nvir, spin):
    '''
    Fukui matrix of the type: F_pp\sigma,ia\tau
    degocc, degvir: degeneracy of the occupied and virtual orbital of \sigma = \tau spin
    nocc, nvir: number of occupied and virtual orbital of \tau spin
    spin: aa, ab, ba, bb
    to do: averge the diagonal elements since the off-diagonal elements are already averaged in mat_u_mk
    '''
    chkf = h5py.File(erifile, 'a')
    nmo = nocc + nvir
    arr = np.arange(nmo)
    mat_u = chkf[f'mat_u_mk_{spin}']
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
    
    chkf[f'fmat_{spin}'][:, :, :] = fmat
    chkf.close()
    return 0

def mat_fmat(erifile):
    chkf = h5py.File(erifile, 'a')
    nocc_a = chkf['nocc_a'][()]
    nvir_a = chkf['nvir_a'][()]
    degocc_a = chkf['degocc_a'][:]
    degvir_a = chkf['degvir_a'][:]
    fukuimat(erifile, degocc_a, degvir_a, nocc_a, nvir_a, spin='aa')
    if chkf['wfntyp'][()] == b'U':
        nocc_b = chkf['nocc_b'][()]
        nvir_b = chkf['nvir_b'][()]
        degocc_b = chkf['degocc_b'][:]
        degvir_b = chkf['degvir_b'][:]
        fukuimat(erifile, None, None, nocc_b, nvir_b, spin='ab')
        fukuimat(erifile, None, None, nocc_a, nvir_a, spin='ba')
        fukuimat(erifile, degocc_b, degvir_b, nocc_b, nvir_b, spin='bb')

def mat_eri(mol, erifile):

    chkf = h5py.File(erifile, 'a', driver='mpio', comm=comm)
    eri = chkf['eri']

    bset = mol.ao_loc
    nshl = len(bset) - 1
    shl_blocks = np.array([(i0, j0, k0, l0) 
                       for i0 in range(nshl) 
                       for j0 in range(nshl)
                       for k0 in range(nshl) 
                       for l0 in range(nshl)], dtype=np.int32) 

    for idx, (i0, j0, k0, l0) in enumerate(shl_blocks):
        if idx % size != rank:
            continue
        istart, iend = bset[i0], bset[i0+1]
        jstart, jend = bset[j0], bset[j0+1]
        kstart, kend = bset[k0], bset[k0+1]
        lstart, lend = bset[l0], bset[l0+1]
        int2e_block = mol.intor('int2e', shls_slice=(i0, i0+1, j0, j0+1, k0, k0+1, l0, l0+1))
        eri[istart:iend, jstart:jend, kstart:kend, lstart:lend] = int2e_block
    comm.Barrier()
    chkf.close()

    return 0

def cdmft_kernel(mol, erifile, memlimt):
    '''
    Kernel to compute the coupled-perturbed, Fukui and Hardness matrices from CDMFT
    '''
    chkf = h5py.File(erifile, 'a', driver='mpio', comm=comm)
    wfntyp = chkf['wfntyp'][()] # b'R', b'U', b'RO'
    chkf.close()

    time1 = time.time()
    mat_eri(mol, erifile)
    time2 = time.time()
    if rank == 0:
        print(f"Total ERI computation time: {time2 - time1:.2f} seconds")
    comm.Barrier()
    
    time1 = time.time()
    ao2mo(erifile, memlimit=memlimt)
    time2 = time.time()
    if rank == 0:
        print(f"Total AO to MO transformation time: {time2 - time1:.2f} seconds")
    comm.Barrier()

    if rank == 0:
        time1 = time.time()
        mat_cp_add_jk(erifile)
        mat_cp_add_epsilon(erifile)
        time2 = time.time()
        print(f"RPA CP matrix construction time: {time2 - time1:.2f} seconds")
    comm.Barrier()

    time1 = time.time()
    mat_cp_add_fxc(erifile, memlimit=memlimt)
    time2 = time.time()
    if rank == 0:
        print(f"DFA CP matrix construction time: {time2 - time1:.2f} seconds")
    comm.Barrier()

    if rank == 0:
        time1 = time.time()
        mat_orbs(erifile)
        time2 = time.time()
        print(f"Orbital matrices construction time: {time2 - time1:.2f} seconds")
        time1 = time.time()
        mat_aom(erifile)
        time2 = time.time()
        print(f"Atomic overlap matrices construction time: {time2 - time1:.2f} seconds")
    comm.Barrier()

    time1 = time.time()
    if wfntyp == b'U':
        mat_u_ms_mix(erifile)
        mat_u_mk_mix(erifile)
    else:
        mat_u_ms_pure(erifile)
        mat_u_mk_pure(erifile)
    time2 = time.time()
    if rank == 0:
        print(f"U matrix from CP-SCF equation solving time: {time2 - time1:.2f} seconds")
    comm.Barrier()

    if rank == 0:
        time1 = time.time()
        mat_fmat(erifile)
        time2 = time.time()
        print(f"Fukui matrix construction time: {time2 - time1:.2f} seconds")
        # mat_lrm(erifile) # to be implemented

    comm.Barrier()

    return 0

def cdft_n0v2(fp, wfntyp):
    if wfntyp == b'R':
        uu = fp['mat_u_ms_a'][:]
        ss = fp['aom_a'][:]
        ret_a = -4 * np.einsum('pij,qij->pq', uu, ss)
        ret_b = None
    elif wfntyp == b'U':
        uu = fp['mat_u_ms_a'][:]
        ss = fp['aom_a'][:]
        ret_a = -2 * np.einsum('pij,qij->pq', uu, ss)
        uu = fp['mat_u_ms_b'][:]
        ss = fp['aom_b'][:]
        ret_b = -2 * np.einsum('pij,qij->pq', uu, ss)
    elif wfntyp == b'RO':
        raise NotImplementedError('RO type wfn is not implemented yet!')
    else:
        raise TypeError('Unknown wfn type!')

    return ret_a, ret_b

def cdft_n1v1(fp, wfntyp):
    if wfntyp == b'R':
        # method 1: use u_ms
        # uu = fp['mat_u_ms_a'][:]
        # kk = fp['mat_fukui_aa'][:]
        # ss = fp['ffaom_a'][:]
        # ret_a = ss - np.einsum('pij,kij->pk', uu, kk)

        # method 2: use u_mk
        uu = fp['mat_u_mk_aa'][:]
        ss = fp['aom_a'][:]
        ff = fp['ffaom_a'][:]
        ret_a = ff - np.einsum('pij,kij->kp', uu, ss)
        ret_b = None
    elif wfntyp == b'U':
        # # method 1: use u_ms
        # # alpha spin fukui
        # uu = fp['mat_u_ms_a'][:]
        # ss = fp['ffaom_a'][:]
        # kk = fp['mat_fukui_aa'][:]
        # ret_a = ss - np.einsum('pij,kij->pk', uu, kk)
        # uu = fp['mat_u_ms_b'][:]
        # kk = fp['mat_fukui_ab'][:]
        # ret_a -= np.einsum('pij,kij->pk', uu, kk)
        # # beta spin fukui
        # uu = fp['mat_u_ms_b'][:]
        # ss = fp['ffaom_b'][:]
        # kk = fp['mat_fukui_bb'][:]
        # ret_b = ss - np.einsum('pij,kij->pk', uu, kk)
        # uu = fp['mat_u_ms_a'][:]
        # kk = fp['mat_fukui_ba'][:]
        # ret_b -= np.einsum('pij,kij->pk', uu, kk)

        # method 2: use u_mk
        # alpha spin fukui
        ff = fp['ffaom_a'][:]
        uu = fp['mat_u_mk_aa'][:]
        ss = fp['aom_a'][:]
        ret_a = ff - np.einsum('pij,kij->kp', uu, ss)
        uu = fp['mat_u_mk_ab'][:]
        ss = fp['aom_b'][:]
        ret_a -= np.einsum('pij,kij->kp', uu, ss)
        # beta spin fukui
        ff = fp['ffaom_b'][:]
        uu = fp['mat_u_mk_bb'][:]
        ss = fp['aom_b'][:]
        ret_b = ff - np.einsum('pij,kij->kp', uu, ss)
        uu = fp['mat_u_mk_ba'][:]
        ss = fp['aom_a'][:]
        ret_b -= np.einsum('pij,kij->kp', uu, ss)

    elif wfntyp == b'RO':
        raise NotImplementedError('RO type wfn is not implemented yet!')
    else:
        raise TypeError('Unknown wfn type!')

    return ret_a, ret_b

def cdft_n2v0(fp, wfntyp):
    if wfntyp == b'R':
        f4 = fp['mat_eta_4f_aa'][:]
        uu = fp['mat_u_mk_aa'][:]
        fe = fp['mat_eta_aa'][:]
        ret_aa = f4 - np.einsum('pij,qij->pq', uu, fe)
        if 'dfa_exx' in fp:
            uu = fp['fmat_aa'][:]
            fe = fp['mat_eta_xx_aa'][:]
            ret_aa -= fp['dfa_exx'] * np.einsum('pij,qij->pq', uu, fe)
        ret_ab = ret_ba = ret_bb = None
    elif wfntyp == b'U':
        # alpha-alpha spin hardness
        f4 = fp['mat_eta_4f_aa'][:]
        uu = fp['mat_u_mk_aa'][:]
        fe = fp['mat_eta_aa'][:]
        ret_aa = f4 - np.einsum('pij,qij->pq', uu, fe)
        uu = fp['mat_u_mk_ab'][:]
        fe = fp['mat_eta_ab'][:]
        ret_aa -= np.einsum('pij,qij->pq', uu, fe)
        # alpha-beta spin hardness
        f4 = fp['mat_eta_4f_ab'][:]
        uu = fp['mat_u_mk_aa'][:]
        fe = fp['mat_eta_ba'][:]
        ret_ab = f4 - np.einsum('pij,qij->pq', uu, fe)
        uu = fp['mat_u_mk_ab'][:]
        fe = fp['mat_eta_bb'][:]
        ret_ab -= np.einsum('pij,qij->pq', uu, fe)
        # beta-alpha spin hardness
        f4 = fp['mat_eta_4f_ba'][:]
        uu = fp['mat_u_mk_ba'][:]
        fe = fp['mat_eta_aa'][:]
        ret_ba = f4 - np.einsum('pij,qij->pq', uu, fe)
        uu = fp['mat_u_mk_bb'][:]
        fe = fp['mat_eta_ab'][:]
        ret_ba -= np.einsum('pij,qij->pq', uu, fe)
        # beta-beta spin hardness
        f4 = fp['mat_eta_4f_bb'][:]
        uu = fp['mat_u_mk_ba'][:]
        fe = fp['mat_eta_ba'][:]
        ret_bb = f4 - np.einsum('pij,qij->pq', uu, fe)
        uu = fp['mat_u_mk_bb'][:]
        fe = fp['mat_eta_bb'][:]
        ret_bb -= np.einsum('pij,qij->pq', uu, fe)
        if 'dfa_exx' in fp:
            # alpha-alpha spin
            uu = fp['fmat_aa'][:]
            fe = fp['mat_eta_xx_aa'][:]
            ret_aa -= fp['dfa_exx'] * np.einsum('pij,qij->pq', uu, fe)
            # beta-beta spin
            uu = fp['fmat_bb'][:]
            fe = fp['mat_eta_xx_bb'][:]
            ret_bb -= fp['dfa_exx'] * np.einsum('pij,qij->pq', uu, fe)

    elif wfntyp == b'RO':
        raise NotImplementedError('RO type wfn is not implemented yet!')
    else:
        raise TypeError('Unknown wfn type!')

    return ret_aa, ret_ab, ret_ba, ret_bb

def cdft_kernel(erifile):
    '''
    Kernel function to evaluate CDFT response functions
    '''
    if rank == 0:
        chkf = h5py.File(erifile, 'a')

        lrf_a, lrf_b = cdft_n0v2(chkf, chkf['wfntyp'][()])
        ff_a, ff_b = cdft_n1v1(chkf, chkf['wfntyp'][()])
        eta_aa, eta_ab, eta_ba, eta_bb = cdft_n2v0(chkf, chkf['wfntyp'][()])

        chkf['cdft_lrf_a'][:, :] = lrf_a
        chkf['cdft_ff_a'][:, :] = ff_a
        chkf['cdft_eta_aa'][:, :] = eta_aa
        if chkf['wfntyp'][()] == b'U':
            chkf['cdft_lrf_b'][:, :] = lrf_b
            chkf['cdft_ff_b'][:, :] = ff_b
            chkf['cdft_eta_ab'][:, :] = eta_ab
            chkf['cdft_eta_ba'][:, :] = eta_ba
            chkf['cdft_eta_bb'][:, :] = eta_bb

        chkf.close()
    comm.Barrier()

    return 0


def wfn_info(erifile, mf, dfa, part):

    if rank == 0:
        wfntyp = check_wfn_type(mf)

        if wfntyp == 'R':
            moene_a = mf.mo_energy
            moene_b = None
            mocoef_a = mf.mo_coeff
            mocoef_b = None
            moocc_a = mf.mo_occ
            moocc_b = None
            nocc_a = np.count_nonzero(moocc_a == 2.0)
            nvir_a = np.count_nonzero(moocc_a == 0.0)
            nocc_b = nvir_b = None
            degocc_a, degvir_a = get_degeneracy(moene_a, nocc_a, nvir_a)
            degocc_b = degvir_b = None
            fxc = eval_fxc_pyscf(mf, dfa[0], dfa[1], dfa[2], spin="unpolarized")
            # fxc = eval_fxc(mf, dfa[0], dfa[1], dfa[2], spin='unpolarized')
        elif wfntyp == 'U':
            moene_a, moene_b = mf.mo_energy
            mocoef_a, mocoef_b = mf.mo_coeff
            moocc_a, moocc_b = mf.mo_occ
            nocc_a = np.count_nonzero(moocc_a == 1.0)
            nvir_a = np.count_nonzero(moocc_a == 0.0)
            nocc_b = np.count_nonzero(moocc_b == 1.0)
            nvir_b = np.count_nonzero(moocc_b == 0.0)
            degocc_a, degvir_a = get_degeneracy(moene_a, nocc_a, nvir_a)
            degocc_b, degvir_b = get_degeneracy(moene_b, nocc_b, nvir_b)
            fxc = eval_fxc_pyscf(mf, dfa[0], dfa[1], dfa[2], spin="polarized")
            # fxc = eval_fxc(mf, dfa[0], dfa[1], dfa[2], spin='polarized')
        elif wfntyp == 'RO':
            raise NotImplementedError("CDFT evaluation for RO wavefunction not implemented")
        else:
            raise TypeError("Unknown wavefunction type")

        coords = mf.grids.coords
        weights = mf.grids.weights
        aoval = dft.numint.eval_ao(mf.mol, coords)
        wgt = aim.get_aimweights(mf, part)
        geom = mf.mol.atom_coords()
        atomlist = mf.mol.atom_charges()
        natom = mf.mol.natm
        data = dict(wfntyp=wfntyp,     geom=geom,
                    atomlist=atomlist, natom=natom,
                    nocc_a=nocc_a,     nocc_b=nocc_b,
                    nvir_a=nvir_a,     nvir_b=nvir_b,
                    moene_a=moene_a,   moene_b=moene_b,
                    mocoef_a=mocoef_a, mocoef_b=mocoef_b,
                    moocc_a=moocc_a,   moocc_b=moocc_b,
                    degocc_a=degocc_a, degocc_b=degocc_b,
                    degvir_a=degvir_a, degvir_b=degvir_b,
                    coords=coords,     aoval=aoval,
                    weights=weights,   wgt=wgt,
                    fxc=fxc,           
                    )
    else:
        data = None
    comm.Barrier()

    # broadcast data to all processes
    data = comm.bcast(data, root=0)

    chkf = h5py.File(erifile, "a", driver="mpio", comm=comm)
    str_dtype = h5py.string_dtype(encoding="utf-8", length=100)
    natom = data["natom"]
    nocc_a = data["nocc_a"]
    nocc_b = data["nocc_b"]
    nvir_a = data["nvir_a"]
    nvir_b = data["nvir_b"]
    nmo = nocc_a + nvir_a
    npts = data["coords"].shape[0]

    chkf.create_dataset("natom", shape=(), dtype=np.int32)
    chkf.create_dataset("geom", shape=(natom, 3), dtype=np.float64)
    chkf.create_dataset("atomlist", shape=(natom), dtype=np.int32)
    chkf.create_dataset("wfntyp", shape=(), dtype=str_dtype)
    chkf.create_dataset("aoval", shape=(npts, nmo), dtype=np.float64)
    chkf.create_dataset("coords", shape=(npts, 3), dtype=np.float64)
    chkf.create_dataset("weights", shape=(npts), dtype=np.float64)
    chkf.create_dataset("dfa_xc", shape=() if dfa[1] is None else (2,), dtype=str_dtype)
    chkf.create_dataset("dfa_type", shape=(), dtype=str_dtype)
    chkf.create_dataset("dfa_xx", shape=(), dtype=np.float64)
    chkf.create_dataset("dfa_fxc", shape=(npts) if nocc_b is None else (npts, 3), dtype=np.float64) # LDA
    chkf.create_dataset("wgt", shape=(npts, natom), dtype=np.float64)
    chkf.create_dataset("mocoef_a", shape=(nmo, nmo), dtype=np.float64)
    chkf.create_dataset("moene_a", shape=(nmo), dtype=np.float64)
    chkf.create_dataset("moocc_a", shape=(nmo), dtype=np.float64)
    chkf.create_dataset("nocc_a", shape=(), dtype=np.int32)
    chkf.create_dataset("nvir_a", shape=(), dtype=np.int32)
    chkf.create_dataset("degocc_a", shape=(nocc_a), dtype=np.int32)
    chkf.create_dataset("degvir_a", shape=(nvir_a), dtype=np.int32)
    if nocc_b and nvir_b is not None:
        chkf.create_dataset("mocoef_b", shape=(nmo, nmo), dtype=np.float64)
        chkf.create_dataset("moene_b", shape=(nmo), dtype=np.float64)
        chkf.create_dataset("moocc_b", shape=(nmo), dtype=np.float64)
        chkf.create_dataset("nocc_b", shape=(), dtype=np.int32)
        chkf.create_dataset("nvir_b", shape=(), dtype=np.int32)
        chkf.create_dataset("degocc_b", shape=(nocc_b), dtype=np.int32)
        chkf.create_dataset("degvir_b", shape=(nvir_b), dtype=np.int32)

    # AO two-electron integral
    chkf.create_dataset("eri", shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=True)
    chkf.create_dataset("eri_buf", shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=True)
    # MO two-electron integral
    chkf.create_dataset("pqrs_aa", shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=True)
    if nocc_b and nvir_b is not None:
        chkf.create_dataset("pqrs_ab", shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=True)
        chkf.create_dataset("pqrs_bb", shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=True)
    # mat_cp
    chkf.create_dataset("mat_cp_aa", shape=(nocc_a, nvir_a, nocc_a, nvir_a), dtype=np.float64, chunks=True)
    if nocc_b and nvir_b is not None:
        chkf.create_dataset("mat_cp_ab", shape=(nocc_a, nvir_a, nocc_b, nvir_b), dtype=np.float64, chunks=True)
        chkf.create_dataset("mat_cp_bb", shape=(nocc_b, nvir_b, nocc_b, nvir_b), dtype=np.float64, chunks=True)
    # mat_fukui
    chkf.create_dataset("mat_fukui_aa", shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=True)
    if nocc_b and nvir_b is not None:
        chkf.create_dataset("mat_fukui_ab", shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=True)
        chkf.create_dataset("mat_fukui_ba", shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=True)
        chkf.create_dataset("mat_fukui_bb", shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=True)
    # aom
    chkf.create_dataset("aom_a", shape=(natom, nocc_a, nvir_a), dtype=np.float64, chunks=True)
    if nocc_b and nvir_b is not None:
        chkf.create_dataset("aom_b", shape=(natom, nocc_b, nvir_b), dtype=np.float64, chunks=True)
    # ffaom
    chkf.create_dataset("ffaom_a", shape=(natom, nocc_a + nvir_a), dtype=np.float64, chunks=True)
    if nocc_b and nvir_b is not None:
        chkf.create_dataset("ffaom_b", shape=(natom, nocc_b + nvir_b), dtype=np.float64, chunks=True)
    # mat_eta
    chkf.create_dataset("mat_eta_aa", shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=True)
    if nocc_b and nvir_b is not None:
        chkf.create_dataset("mat_eta_ab", shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=True)
        chkf.create_dataset("mat_eta_ba", shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=True)
        chkf.create_dataset("mat_eta_bb", shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=True)
    # mat_eta_4f
    chkf.create_dataset("mat_eta_4f_aa", shape=(nmo, nmo), dtype=np.float64, chunks=True)
    if nocc_b and nvir_b is not None:
        chkf.create_dataset("mat_eta_4f_ab", shape=(nmo, nmo), dtype=np.float64, chunks=True)
        chkf.create_dataset("mat_eta_4f_ba", shape=(nmo, nmo), dtype=np.float64, chunks=True)
        chkf.create_dataset("mat_eta_4f_bb", shape=(nmo, nmo), dtype=np.float64, chunks=True)
    # mat_eta_xx
    chkf.create_dataset("mat_eta_xx_aa", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=True)
    if nocc_b and nvir_b is not None:
        chkf.create_dataset("mat_eta_xx_bb", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=True)
    # mat_u_ms
    chkf.create_dataset("mat_u_ms_a", shape=(natom, nocc_a, nvir_a), dtype=np.float64, chunks=True)
    if nocc_b and nvir_b is not None:
        chkf.create_dataset("mat_u_ms_b", shape=(natom, nocc_b, nvir_b), dtype=np.float64, chunks=True)
    # mat_u_mk
    chkf.create_dataset("mat_u_mk_aa", shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=True)
    if nocc_b and nvir_b is not None:
        chkf.create_dataset("mat_u_mk_ab", shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=True)
        chkf.create_dataset("mat_u_mk_ba", shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=True)
        chkf.create_dataset("mat_u_mk_bb", shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=True)
    # fmat
    chkf.create_dataset("fmat_aa", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=True)
    if nocc_b and nvir_b is not None:
        chkf.create_dataset("fmat_ab", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=True)
        chkf.create_dataset("fmat_ba", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=True)
        chkf.create_dataset("fmat_bb", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=True)
    # cdft_lrf
    chkf.create_dataset("cdft_lrf_a", shape=(natom, natom), dtype=np.float64, chunks=True)
    if nocc_b and nvir_b is not None:
        chkf.create_dataset("cdft_lrf_b", shape=(natom, natom), dtype=np.float64, chunks=True)
    # cdft_ff
    chkf.create_dataset("cdft_ff_a", shape=(natom, nmo), dtype=np.float64, chunks=True)
    if nocc_b and nvir_b is not None:
        chkf.create_dataset("cdft_ff_b", shape=(natom, nmo), dtype=np.float64, chunks=True)
    # cdft_eta
    chkf.create_dataset("cdft_eta_aa", shape=(nmo, nmo), dtype=np.float64, chunks=True)
    if nocc_b and nvir_b is not None:
        chkf.create_dataset("cdft_eta_ab", shape=(nmo, nmo), dtype=np.float64, chunks=True)
        chkf.create_dataset("cdft_eta_ba", shape=(nmo, nmo), dtype=np.float64, chunks=True)
        chkf.create_dataset("cdft_eta_bb", shape=(nmo, nmo), dtype=np.float64, chunks=True)

    if rank == 0:
        chkf['natom'][()] = natom
        chkf['geom'][:, :] = data['geom']
        chkf['atomlist'][:] = data['atomlist']
        chkf['wfntyp'][()] = data['wfntyp']
        chkf['aoval'][:, :] = data['aoval']
        chkf['coords'][:, :] = data['coords']
        chkf['weights'][:] = data['weights']
        if dfa[1] is None:
            chkf['dfa_xc'][()] = dfa[0]
        else:
            chkf['dfa_xc'][:] = dfa
        chkf['dfa_type'][()] = dfa[2]
        chkf['dfa_xx'][()] = dfa[3]
        chkf['dfa_fxc'][...] = data['fxc'] # LDA
        chkf['wgt'][:, :] = data['wgt']
        chkf['mocoef_a'][:, :] = data['mocoef_a']
        chkf['moene_a'][:] = data['moene_a']
        chkf['moocc_a'][:] = data['moocc_a']
        chkf['nocc_a'][()] = nocc_a
        chkf['nvir_a'][()] = nvir_a
        chkf['degocc_a'][:] = data['degocc_a']
        chkf['degvir_a'][:] = data['degvir_a']
        if nocc_b and nvir_b is not None:
            chkf['mocoef_b'][:, :] = data['mocoef_b']
            chkf['moene_b'][:] = data['moene_b']
            chkf['moocc_b'][:] = data['moocc_b']
            chkf['nocc_b'][()] = nocc_b
            chkf['nvir_b'][()] = nvir_b
            chkf['degocc_b'][:] = data['degocc_b']
            chkf['degvir_b'][:] = data['degvir_b']

    comm.Barrier()
    chkf.close()
    return 0

def eval_acdft(mf, dfa, filename, part='Hirshfeld', memlimt=1024): # dfa = exchange, correlation, dft_type, alpha

    comm.Barrier()
    # init chk file
    erifile = filename[:-4]+".h5"
    chkf = h5py.File(erifile, 'w', driver="mpio", comm=comm)
    chkf.close()

    wfn_info(erifile, mf, dfa, part)
    
    if rank == 0:
        print("Starting to compute CDMFT matrices...")
    comm.Barrier()

    cdmft_kernel(mf.mol, erifile, memlimt)

    cdft_kernel(erifile)

    if rank == 0:
        print("Normal termination of CDFT evaluation.")

    return 0


