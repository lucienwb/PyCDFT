import h5py
import time
from mpi4py import MPI
from scipy.linalg import pinv
from scipy.sparse.linalg import LinearOperator, cg, cgs, gmres
from pyscf import scf,gto,dft
from numba import njit, prange
import numpy as np
import pylibxc
import aim
import parallel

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

def mat_aom(erifile, natm, nocc, nvir, moval, weights, wgt, degocc, degvir, spin='a'):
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

    chkf = h5py.File(erifile, 'a')
    aom = chkf.create_dataset('aom_'+spin, data=aom, dtype=np.float64, chunks=True)
    ffaom = chkf.create_dataset('ffaom_'+spin, data=ffaom, dtype=np.float64, chunks=True)
    chkf.close()
    return 0

def ao2mo_ofc(erifile, mocoef_x, stype, memory_limit):
    if stype == 'aa' or stype == 'bb':
        nmo = mocoef_x.shape[1]
        mocoef = mocoef_x
    elif stype == 'ab':
        nmo = mocoef_x[0].shape[1]
        mocoef = mocoef_x[0]
    else:
        raise ValueError("Invalid stype. Must be 'a', 'b', or 'ab'.")
    # Default memory limit
    # memory_limit = 10000  # MB
    dtype_size = 8  # float64
    # Estimate batch size
    limit_bytes = memory_limit * 1024 * 1024
    batch_size = int(limit_bytes // (nmo * nmo * nmo * dtype_size))
    batch_size = max(1, min(batch_size, nmo))
    # AO to MO transformation
    chkf = h5py.File(erifile, 'a')
    ijkl = chkf['eri']
    # Step 1: i -> p
    pjkl = chkf.create_dataset('pjkl', (nmo, nmo, nmo, nmo), dtype=np.float64, chunks=True)
    pjkl[...] = 0.0
    for i_start in range(0, nmo, batch_size):
        i_end = min(nmo, i_start + batch_size)
        mm = ijkl[i_start:i_end, :, :, :][...]
        cc = mocoef[i_start:i_end, :]
        pjkl[...] += np.einsum('ip,ijkl->pjkl', cc, mm)
    # Step 2: j -> q
    pqkl = chkf.create_dataset('pqkl', (nmo, nmo, nmo, nmo), dtype=np.float64, chunks=True)
    pqkl[...] = 0.0
    for j_start in range(0, nmo, batch_size):
        j_end = min(nmo, j_start + batch_size)
        mm = pjkl[:, j_start:j_end, :, :][...]
        cc = mocoef[j_start:j_end, :]
        pqkl[...] += np.einsum('jq, pjkl->pqkl', cc, mm)
    # del chkf['pjkl']

    if stype == 'ab':
        mocoef = mocoef_x[1]

    # Step 3: k -> r
    pqrl = chkf.create_dataset('pqrl', (nmo, nmo, nmo, nmo), dtype=np.float64, chunks=True)
    pqrl[...] = 0.0
    for k_start in range(0, nmo, batch_size):
        k_end = min(nmo, k_start + batch_size)
        mm = pqkl[:, :, k_start:k_end, :][...]
        cc = mocoef[k_start:k_end, :]
        pqrl[...] += np.einsum('kr, pqkl->pqrl', cc, mm)
    # del chkf['pqkl']

    # Step 4: l -> s
    if stype == 'aa':
        pqrs = chkf.create_dataset('pqrs_aa', (nmo, nmo, nmo, nmo), dtype=np.float64, chunks=True, compression="gzip", compression_opts=9)
    elif stype == 'bb':
        pqrs = chkf.create_dataset('pqrs_bb', (nmo, nmo, nmo, nmo), dtype=np.float64, chunks=True, compression="gzip", compression_opts=9)
    elif stype == 'ab':
        pqrs = chkf.create_dataset('pqrs_ab', (nmo, nmo, nmo, nmo), dtype=np.float64, chunks=True, compression="gzip", compression_opts=9)
    else:
        raise ValueError("Unknown stype for ao2mo_ofc.")
    pqrs[...] = 0.0
    for l_start in range(0, nmo, batch_size):
        l_end = min(nmo, l_start + batch_size)
        mm = pqrl[:, :, :, l_start:l_end][...]
        cc = mocoef[l_start:l_end, :]
        pqrs[...] += np.einsum('ls, pqrl->pqrs', cc, mm)
    # del chkf['pqrl']

    chkf.close()
    return 0

def ao2mo(erifile, mocoef_a, mocoef_b, memory_limit, mpi=True):
    if mpi is True:
        parallel.ao2mo_mpi(erifile, mocoef_a, mocoef_a, stype='aa', memory_limit=memory_limit)
        if mocoef_b is not None:
            parallel.ao2mo_mpi(erifile, mocoef_a, mocoef_b, stype='ab', memory_limit=memory_limit)
            parallel.ao2mo_mpi(erifile, mocoef_b, mocoef_b, stype='bb', memory_limit=memory_limit)
    else:
        ao2mo_ofc(erifile, mocoef_a, stype='aa', memory_limit=memory_limit)
        if mocoef_b is not None:
            ao2mo_ofc(erifile, (mocoef_a, mocoef_b), stype='ab', memory_limit=memory_limit)
            ao2mo_ofc(erifile, mocoef_b, stype='bb', memory_limit=memory_limit)
    return 0

def mat_cp_add_jk(erifile, alpha, nocc_a, nvir_a, nocc_b, nvir_b, memory_limit):
    if nocc_b is not None and nvir_b is not None:
        coef = 2
    else:
        coef = 4
    nmo = nocc_a + nvir_a
    # Default memory limit
    # memory_limit = 10000  # MB
    dtype_size = 8  # float64
    # Estimate batch size
    limit_bytes = memory_limit * 1024 * 1024
    batch_size = int(limit_bytes // (nmo * nmo * nmo * dtype_size))
    batch_size = max(1, min(batch_size, nmo))
    # Open file
    chkf = h5py.File(erifile, 'a')
    # Add J, K for alpha spin
    pqrs_aa = chkf['pqrs_aa']
    mat_cp_aa_full = chkf.create_dataset('mat_cp_aa_full', shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=True)
    mat_cp_aa_full[...] = 0.0
    for i_start in range(0, nmo, batch_size):
        i_end = min(nmo, i_start + batch_size)
        slab = pqrs_aa[i_start:i_end, :, :, :][...]
        mat_cp_aa_full[i_start:i_end, :, :, :] = coef * slab - alpha * slab.transpose(0,3,2,1) - alpha * slab.transpose(0,2,1,3)
    # truncate pqrs to iajb
    mat_cp_aa = chkf.create_dataset('mat_cp_aa', shape=(nocc_a, nvir_a, nocc_a, nvir_a), dtype=np.float64, chunks=True)
    mat_cp_aa[...] = 0.0
    for i_start in range(0, nocc_a, batch_size):
        i_end = min(nocc_a, i_start + batch_size)
        mat_cp_aa[i_start:i_end, :, :, :] = mat_cp_aa_full[i_start:i_end, nocc_a:, :nocc_a, nocc_a:][...]
    del chkf['mat_cp_aa_full']

    if nocc_b is not None and nvir_b is not None:
        # Add J for mix spin
        pqrs_ab = chkf['pqrs_ab']
        mat_cp_ab_full = chkf.create_dataset('mat_cp_ab_full', shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=True)
        for i_start in range(0, nmo, batch_size):
            i_end = min(nmo, i_start + batch_size)
            slab = pqrs_ab[i_start:i_end, :, :, :][...]
            mat_cp_ab_full[i_start:i_end, :, :, :] = 2 * slab
        # truncate pqrs to iajb
        mat_cp_ab = chkf.create_dataset('mat_cp_ab', shape=(nocc_a, nvir_a, nocc_b, nvir_b), dtype=np.float64, chunks=True)
        for i_start in range(0, nocc_a, batch_size):
            i_end = min(nocc_a, i_start + batch_size)
            mat_cp_ab[i_start:i_end, :, :, :] = mat_cp_ab_full[i_start:i_end, nocc_a:, :nocc_b, nocc_b:][...]
        del chkf['mat_cp_ab_full']

        # Add J, K for beta spin
        pqrs_bb = chkf['pqrs_bb']
        mat_cp_bb_full = chkf.create_dataset('mat_cp_bb_full', shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=True)
        mat_cp_bb_full[...] = 0.0
        for i_start in range(0, nmo, batch_size):
            i_end = min(nmo, i_start + batch_size)
            slab = pqrs_bb[i_start:i_end, :, :, :][...]
            mat_cp_bb_full[i_start:i_end, :, :, :] = 2 * slab - alpha * slab.transpose(0,3,2,1) - alpha * slab.transpose(0,2,1,3)
        # truncate pqrs to iajb
        mat_cp_bb = chkf.create_dataset('mat_cp_bb', shape=(nocc_b, nvir_b, nocc_b, nvir_b), dtype=np.float64, chunks=True)
        for i_start in range(0, nocc_b, batch_size):
            i_end = min(nocc_b, i_start + batch_size)
            mat_cp_bb[i_start:i_end, :, :, :] = mat_cp_bb_full[i_start:i_end, nocc_b:, :nocc_b, nocc_b:][...]
        del chkf['mat_cp_bb_full']

    chkf.close()
    return 0

def mat_cp_add_epsilon(erifile, moene_a, moene_b, nocc_a, nvir_a, nocc_b, nvir_b):
    # Open file
    chkf = h5py.File(erifile, 'a')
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

    chkf = h5py.File(erifile, 'a')

    if 'mat_cp_ab'in chkf:
        coef = 2
    else:
        coef = 4

    mat_cp = chkf[f'mat_cp_{spin}']
    Co = moval[:, :nocc]
    Cv = moval[:, nocc:]

    for i0 in range(0, nocc, batch):
        i1 = min(i0 + batch, nocc)
        for j0 in range(i0, nocc, batch):
            j1 = min(j0 + batch, nocc)
            Co_i = Co[:, i0:i1]
            Co_j = Co[:, j0:j1]
            temp = coef * np.einsum('pi,pa,p,pj,pb,p->iajb',
                                 Co_i, Cv, fxc, Co_j, Cv, weights,
                                 optimize=True)
        # Add, add transpose
        mat_cp[i0:i1, :, j0:j1, :] += temp
        if i0 != j0:
            mat_cp[j0:j1, :, i0:i1, :] += temp.transpose(2,3,0,1)
    chkf.close()
    return 0

def add_fxc_ab(erifile, moval_a, moval_b, fxc, weights, nocc_a, nocc_b, batch):
    chkf = h5py.File(erifile, 'a')
    mat_cp = chkf['mat_cp_ab']
    Co_a = moval_a[:, :nocc_a]
    Cv_a = moval_a[:, nocc_a:]
    Co_b = moval_b[:, :nocc_b]
    Cv_b = moval_b[:, nocc_b:]

    for i0 in range(0, nocc_a, batch):
        i1 = min(i0 + batch, nocc_a)
        for j0 in range(i0, nocc_a, batch):
            j1 = min(j0 + batch, nocc_a)
            Co_i_a = Co_a[:, i0:i1]
            Co_j_b = Co_b[:, j0:j1]
            temp = 2.0 * np.einsum('pi,pa,p,pj,pb,p->iajb',
                                Co_i_a, Cv_a, fxc, Co_j_b, Cv_b, weights,
                                optimize=True)
        # Add, and transpose
        mat_cp[i0:i1, :, j0:j1, :] += temp
        if i0 != j0:
            mat_cp[j0:j1, :, i0:i1, :] += temp.transpose(2,3,0,1)
    chkf.close()
    return 0

def mat_cp_add_fxc(erifile, fxc, aoval, mocoef_a, mocoef_b, weights, nmo, nocc_a, nocc_b, memory_limit):
    dtype_size = 8 # float64
    limit_bytes = memory_limit * 1024 * 1024
    batch_size = int(limit_bytes // (nmo * nmo * dtype_size))
    batch_size = max(1, min(batch_size, nmo))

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

def mat_orbs(erifile, fxc, aoval, mocoef_a, mocoef_b, weights,
             degocc_a, degvir_a, degocc_b, degvir_b,
             nocc_a, nvir_a, nocc_b, nvir_b, alpha):

    chkf = h5py.File(erifile, 'a')
    nmo = nocc_a + nvir_a
    if 'pqrs_ab'in chkf:
        coef = 2
    else:
        coef = 4

    # aa: (fa,fa|ia,aa) (fa,fa|ga,ga)
    pqrs_aa = chkf['pqrs_aa']
    mat_fukui_aa = chkf.create_dataset('mat_fukui_aa', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=True)
    mat_eta_aa = chkf.create_dataset('mat_eta_aa', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=True)
    mat_eta_4f_aa = chkf.create_dataset('mat_eta_4f_aa', shape=(nmo, nmo), dtype=np.float64, chunks=True)
    mat_eta_xx_aa = chkf.create_dataset('mat_eta_xx_aa', shape=(nmo, nmo, nmo), dtype=np.float64, chunks=True)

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
        mat_fukui_ab = chkf.create_dataset('mat_fukui_ab', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=True)
        mat_eta_ab = chkf.create_dataset('mat_eta_ab', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=True)
        mat_eta_4f_ab = chkf.create_dataset('mat_eta_4f_ab', shape=(nmo, nmo), dtype=np.float64, chunks=True)
        for i in range(nmo):
            mat_fukui_ab[i, :, :] = 2 * pqrs_ab[i, i, :nocc_b, nocc_b:]
            mat_eta_ab[i, :, :] = pqrs_ab[i, i, :nocc_b, nocc_b:]
            for j in range(nmo):
                mat_eta_4f_ab[i, j] = pqrs_ab[i, i, j, j]
        # ba: (fb,fb|ia,aa) (fb,fb|ga,ga)
        mat_fukui_ba = chkf.create_dataset('mat_fukui_ba', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=True)
        mat_eta_ba = chkf.create_dataset('mat_eta_ba', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=True)
        mat_eta_4f_ba = chkf.create_dataset('mat_eta_4f_ba', shape=(nmo, nmo), dtype=np.float64, chunks=True)
        for i in range(nmo):
            mat_fukui_ba[i] = 2 * pqrs_ab[:nocc_a, nocc_a:, i, i]
            mat_eta_ba[i] = pqrs_ab[:nocc_a, nocc_a:, i, i]
            for j in range(nmo):
                mat_eta_4f_ba[i, j] = pqrs_ab[j, j, i, i]

        # bb: (fb,fb|ib,ab) (fb,fb|gb,gb)
        mat_fukui_bb = chkf.create_dataset('mat_fukui_bb', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=True)
        mat_eta_bb = chkf.create_dataset('mat_eta_bb', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=True)
        mat_eta_4f_bb = chkf.create_dataset('mat_eta_4f_bb', shape=(nmo, nmo), dtype=np.float64, chunks=True)
        mat_eta_xx_bb = chkf.create_dataset('mat_eta_xx_bb', shape=(nmo, nmo, nmo), dtype=np.float64, chunks=True)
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
    chkf = h5py.File(erifile, 'a')
    mat_cp = chkf['mat_cp_aa']
    mat_fukui = chkf['mat_fukui_aa']
    nmo, nocc, nvir = mat_fukui.shape
    mat_u_mk_aa = chkf.create_dataset('mat_u_mk_aa', shape=(nmo, nocc, nvir), dtype=np.float64, chunks=True)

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

    print(f"Starting to solve close shell MK type CP-SCF equation:")

    for i in range(nmo):
        print(f"  Orbital {i+1} / {nmo}")
        rhs = mat_fukui[i].astype(np.float64).ravel()

        sol, info = cg(op, rhs, atol=1e-8, maxiter=800)
        
        if info > 0:
            print(f"    [!] Orbital {i+1} CG not converged after {info} iter")
        elif info < 0:
            print(f"    [!] Orbital {i+1} CG failed (info={info})")
            
        mat_u_mk_aa[i] = sol.reshape(nocc, nvir)

    chkf.close()
    return 0

def mat_u_mk_mix(erifile):
    chkf = h5py.File(erifile, 'a')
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
    mat_u_mk_aa = chkf.create_dataset('mat_u_mk_aa', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=True)
    mat_u_mk_ab = chkf.create_dataset('mat_u_mk_ab', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=True)
    # second iter-solver
    mat_u_mk_ba = chkf.create_dataset('mat_u_mk_ba', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=True)
    mat_u_mk_bb = chkf.create_dataset('mat_u_mk_bb', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=True)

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

    print(f"Starting to solve open shell MK type CP-SCF equation:")

    for i in range(nmo):
        print(f"  Orbital {i+1} / {nmo}")
        rhs1_a = mat_fukui_aa[i].astype(np.float64)
        rhs1_b = mat_fukui_ab[i].astype(np.float64)
        rhs1 = np.concatenate((rhs1_a.ravel(), rhs1_b.ravel()))
        rhs2_a = mat_fukui_ba[i].astype(np.float64)
        rhs2_b = mat_fukui_bb[i].astype(np.float64)
        rhs2 = np.concatenate((rhs2_a.ravel(), rhs2_b.ravel()))

        sol1, info1 = cg(op, rhs1, atol=1e-8, maxiter=1000) # cg, cgs, gmres
        sol2, info2 = cg(op, rhs2, atol=1e-8, maxiter=1000) # cg, cgs, gmres

        if info1 > 0:
            print(f"    [!] Orbtial {i+1} CG not converged for alpha spin after {info1} iter")
        elif info2 > 0:
            print(f"    [!] Orbtial {i+1} CG not converged for beta spin after {info1} iter")
        elif info1 < 0:
            print(f"    [!] Orbtial {i+1} CG failed for alpha spin (info={info1})")
        elif info2 < 0:
            print(f"    [!] Orbtial {i+1} CG failed for beta spin (info={info1})")
        
        mat_u_mk_aa[i] = sol1[:nocc_a * nvir_a].reshape(nocc_a, nvir_a)
        mat_u_mk_ab[i] = sol1[nocc_a * nvir_a:].reshape(nocc_b, nvir_b)
        mat_u_mk_ba[i] = sol2[:nocc_a * nvir_a].reshape(nocc_a, nvir_a)
        mat_u_mk_bb[i] = sol2[nocc_a * nvir_a:].reshape(nocc_b, nvir_b)

    chkf.close()

    return 0

def mat_u_ms_pure(erifile):
    chkf = h5py.File(erifile, 'a')
    mat_cp = chkf['mat_cp_aa']
    aom = chkf['aom_a']
    natm, nocc, nvir = aom.shape
    mat_u_ms_a = chkf.create_dataset('mat_u_ms_a', shape=(natm, nocc, nvir), dtype=np.float64, chunks=True)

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

    print(f"Starting to solve close shell MS type CP-SCF equation:")

    for i in range(natm):
        print(f"  Atom {i+1} / {natm}")
        rhs = aom[i].astype(np.float64).ravel()

        sol, info = cg(op, rhs, atol=1e-8, maxiter=800)
        
        if info > 0:
            print(f"    [!] Atom {i+1} CG not converged after {info} iter")
        elif info < 0:
            print(f"    [!] Atom {i+1} CG failed (info={info})")
            
        mat_u_ms_a[i] = sol.reshape(nocc, nvir)

    chkf.close()
    return 0

def mat_u_ms_mix(erifile):
    chkf = h5py.File(erifile, 'a')
    mat_cp_aa = chkf['mat_cp_aa']
    mat_cp_ab = chkf['mat_cp_ab']
    mat_cp_bb = chkf['mat_cp_bb']
    aom_a = chkf['aom_a']
    aom_b = chkf['aom_b']
    natm, nocc_a, nvir_a = aom_a.shape
    natm, nocc_b, nvir_b = aom_b.shape
    mat_u_ms_a = chkf.create_dataset('mat_u_ms_a', shape=(natm, nocc_a, nvir_a), dtype=np.float64, chunks=True)
    mat_u_ms_b = chkf.create_dataset('mat_u_ms_b', shape=(natm, nocc_b, nvir_b), dtype=np.float64, chunks=True)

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

    print(f"Starting to solve open shell MS type CP-SCF equation:")

    for i in range(natm):
        print(f"  Atom {i+1} / {natm}")
        rhs_a = aom_a[i].astype(np.float64)
        rhs_b = aom_b[i].astype(np.float64)
        rhs = np.concatenate((rhs_a.ravel(), rhs_b.ravel()))

        sol, info = cg(op, rhs, atol=1e-8, maxiter=1000) # cg, cgs, gmres

        if info > 0:
            print(f"    [!] Atom {i+1} CG not converged after {info} iter")
        elif info < 0:
            print(f"    [!] Atom {i+1} CG failed (info={info})")
        
        mat_u_ms_a[i] = sol[:nocc_a * nvir_a].reshape(nocc_a, nvir_a)
        mat_u_ms_b[i] = sol[nocc_a * nvir_a:].reshape(nocc_b, nvir_b)

    chkf.close()

    return 0

def mat_fmat(erifile, degocc, degvir, nocc, nvir, spin):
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

    chkf.create_dataset(f'fmat_{spin}', data=fmat, dtype=np.float64, chunks=True)
    return 0

def cdmft_kernel(mol, coords, weights, wgt, fxc, alpha, erifile,
               moene_a, moene_b, mocoef_a, mocoef_b,
               nocc_a, nvir_a, nocc_b, nvir_b,
               degocc_a, degvir_a, degocc_b, degvir_b, memlimt=4000):
    '''
    Kernel to compute the coupled-perturbed, Fukui and Hardness matrices from CDMFT
    '''
    chkf = h5py.File(erifile, 'a')
    # create dataset: eri
    time1 = time.time()
    chkf.create_dataset('eri', data=mol.intor('int2e'), compression="gzip", compression_opts=9)
    time2 = time.time()
    print(f"ERI integral computation time: {time2 - time1:.2f} seconds")
    chkf.close()
    # create dataset: pqrs_aa, pqrs_ab, pqrs_bb
    time1 = time.time()
    ao2mo(erifile, mocoef_a, mocoef_b, memory_limit=memlimt, mpi=True)
    time2 = time.time()
    print(f"AO to MO transformation time: {time2 - time1:.2f} seconds")
    # create dataset: mat_cp_aa, mat_cp_ab, mat_cp_bb
    time1 = time.time()
    mat_cp_add_jk(erifile, alpha, nocc_a, nvir_a, nocc_b, nvir_b, memory_limit=memlimt)
    mat_cp_add_epsilon(erifile, moene_a, moene_b, nocc_a, nvir_a, nocc_b, nvir_b)
    time2 = time.time()
    print(f"RPA CP matrix construction time: {time2 - time1:.2f} seconds")
    # modify dataset: add fxc kernel to mat_cp
    time1 = time.time()
    aoval = dft.numint.eval_ao(mol, coords)
    mat_cp_add_fxc(erifile, fxc, aoval, mocoef_a, mocoef_b,
                   weights, nocc_a + nvir_a, nocc_a, nocc_b, memory_limit=memlimt)
    time2 = time.time()
    print(f"DFA CP matrix construction time: {time2 - time1:.2f} seconds")
    # create dataset: mat_ff, mat_eta_ff, mat_eta_jb
    time1 = time.time()
    mat_orbs(erifile, fxc, aoval, mocoef_a, mocoef_b, weights,
             degocc_a, degvir_a, degocc_b, degvir_b,
             nocc_a, nvir_a, nocc_b, nvir_b, alpha)
    time2 = time.time()
    print(f"Orbital matrices construction time: {time2 - time1:.2f} seconds")
    # create dataset: aom_a, aom_b
    mat_aom(erifile, mol.natm, nocc_a, nvir_a, np.dot(aoval, mocoef_a), weights, wgt, degocc_a, degvir_a, spin='a')
    if moene_b is not None:
        mat_aom(erifile, mol.natm, nocc_b, nvir_b, np.dot(aoval, mocoef_b), weights, wgt, degocc_b, degvir_b, spin='b')
    # create dataset: mat_u_ms_a, mat_u_ms_b, mat_u_mk_aa, mat_u_mk_ab, mat_u_mk_ba, mat_u_mk_bb
    if moene_b is not None:
        mat_u_ms_mix(erifile)
        mat_u_mk_mix(erifile)
    else:
        mat_u_ms_pure(erifile)
        mat_u_mk_pure(erifile)
    # create dataset: fmat_aa, fmat_ab, fmat_ba, fmat_bb
    if moene_b is not None:
        mat_fmat(erifile, degocc_a, degvir_a, nocc_a, nvir_a, spin='aa')
        mat_fmat(erifile, None, None, nocc_b, nvir_b, spin='ab')
        mat_fmat(erifile, None, None, nocc_a, nvir_a, spin='ba')
        mat_fmat(erifile, degocc_b, degvir_b, nocc_b, nvir_b, spin='bb')
    else:
        mat_fmat(erifile, degocc_a, degvir_a, nocc_a, nvir_a, spin='aa')
    # create dataset: lrm_aa, lrm_ab, lrm_bb
    # mat_lrm(erifile)

    return 0

def cdft_n0v2(fp, wfntyp):
    if wfntyp == 'R':
        uu = fp['mat_u_ms_a'][:]
        ss = fp['aom_a'][:]
        ret = -4 * np.einsum('pij,qij->pq', uu, ss)
    elif wfntyp == 'U':
        uu = fp['mat_u_ms_a'][:]
        ss = fp['aom_a'][:]
        ret = -2 * np.einsum('pij,qij->pq', uu, ss)
        uu = fp['mat_u_ms_b'][:]
        ss = fp['aom_b'][:]
        ret += -2 * np.einsum('pij,qij->pq', uu, ss)
    elif wfntyp == 'RO':
        raise NotImplementedError('RO type wfn is not implemented yet!')
    else:
        raise TypeError('Unknown wfn type!')

    return ret

def cdft_n1v1(fp, wfntyp):
    if wfntyp == 'R':
        # method 1: use u_ms
        # uu = fp['mat_u_ms_a'][:]
        # kk = fp['mat_fukui_aa'][:]
        # ss = fp['ffaom_a'][:]
        # ret = ss - np.einsum('pij,kij->pk', uu, kk)

        # method 2: use u_mk
        uu = fp['mat_u_mk_aa'][:]
        ss = fp['aom_a'][:]
        ff = fp['ffaom_a'][:]
        ret = ff - np.einsum('pij,kij->kp', uu, ss)
    elif wfntyp == 'U':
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
        # ret = np.array([ret_a, ret_b])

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
        ret = np.array([ret_a, ret_b])

    elif wfntyp == 'RO':
        raise NotImplementedError('RO type wfn is not implemented yet!')
    else:
        raise TypeError('Unknown wfn type!')

    return ret

def cdft_n2v0(fp, wfntyp):
    if wfntyp == 'R':
        f4 = fp['mat_eta_4f_aa'][:]
        uu = fp['mat_u_mk_aa'][:]
        fe = fp['mat_eta_aa'][:]
        ret = f4 - np.einsum('pij,qij->pq', uu, fe)
        if 'dfa_exx' in fp:
            uu = fp['fmat_aa'][:]
            fe = fp['mat_eta_xx_aa'][:]
            ret -= fp['dfa_exx'] * np.einsum('pij,qij->pq', uu, fe)
    elif wfntyp == 'U':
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
        
        ret = np.array([ret_aa, ret_ab, ret_ba, ret_bb])

    elif wfntyp == 'RO':
        raise NotImplementedError('RO type wfn is not implemented yet!')
    else:
        raise TypeError('Unknown wfn type!')

    return ret

def cdft_kernel(erifile, wfntyp):
    '''
    Kernel function to evaluate CDFT response functions
    '''
    chkf = h5py.File(erifile, 'a')

    lrf = cdft_n0v2(chkf, wfntyp)
    chkf.create_dataset('cdft_lrf', data=lrf, dtype=np.float64, chunks=True)
    ff = cdft_n1v1(chkf, wfntyp)
    chkf.create_dataset('cdft_ff', data=ff, dtype=np.float64, chunks=True)
    eta = cdft_n2v0(chkf, wfntyp)
    chkf.create_dataset('cdft_eta', data=eta, dtype=np.float64, chunks=True)

    chkf.close()

    return lrf, ff, eta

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

        elif wfntyp == 'RO':
            raise NotImplementedError("CDFT evaluation for RO wavefunction not implemented")
        else:
            raise TypeError("Unknown wavefunction type")

        coords = mf.grids.coords
        weights = mf.grids.weights
        aoval = dft.numint.eval_ao(mf.mol, coords)
        wgt = aim.get_aimweights(mf, part)
        geom = mf.mol.atom_coords()
        atoms = mf.mol.atom_charges()

        data = dict(
            wfntyp=wfntyp,
            geom=geom,
            atoms=atoms,
            aoval=aoval,
            moene_a=moene_a,
            moene_b=moene_b,
            mocoef_a=mocoef_a,
            mocoef_b=mocoef_b,
            moocc_a=moocc_a,
            moocc_b=moocc_b,
            nocc_a=nocc_a,
            nocc_b=nocc_b,
            nvir_a=nvir_a,
            nvir_b=nvir_b,
            degocc_a=degocc_a,
            degocc_b=degocc_b,
            degvir_a=degvir_a,
            degvir_b=degvir_b,
            coords=coords,
            weights=weights,
            fxc=fxc,
            wgt=wgt,
        )
    else:
        data = None

    data = comm.bcast(data, root=0)

    chkf = h5py.File(erifile, "a", driver="mpio", comm=comm)

    str_dtype = h5py.string_dtype(encoding="utf-8", length=2)

    # --- molecular info ---
    mocoef = (data["mocoef_a"] if data["mocoef_b"] is None else np.array([data["mocoef_a"], data["mocoef_b"]]))
    moene = (data["moene_a"] if data["moene_b"] is None else np.array([data["moene_a"], data["moene_b"]]))
    moocc = (data["moocc_a"] if data["moocc_b"] is None else np.array([data["moocc_a"], data["moocc_b"]]))
    nocc = (data["nocc_a"] if data["nocc_b"] is None else np.array([data["nocc_a"], data["nocc_b"]]))
    nvir = (data["nvir_a"] if data["nvir_b"] is None else np.array([data["nvir_a"], data["nvir_b"]]))
    degocc = (data["degocc_a"] if data["degocc_b"] is None else np.array([data["degocc_a"], data["degocc_b"]]))
    degvir = (data["degvir_a"] if data["degvir_b"] is None else np.array([data["degvir_a"], data["degvir_b"]]))

    d_geom = chkf.create_dataset("mol_geom", shape=data["geom"].shape, dtype=np.float64)
    d_atoms = chkf.create_dataset("mol_atoms", shape=data["atoms"].shape, dtype=np.int32)
    d_wfntyp = chkf.create_dataset("mol_wfntyp", shape=(), dtype=str_dtype)
    d_aoval = chkf.create_dataset("mol_aoval", shape=data["aoval"].shape, dtype=np.float64)
    d_coords = chkf.create_dataset("dfa_coords", shape=data["coords"].shape, dtype=np.float64)
    d_weights = chkf.create_dataset("dfa_weights", shape=data["weights"].shape, dtype=np.float64)
    d_xc = chkf.create_dataset("dfa_xc", shape=() if dfa[1] is None else (2,), dtype=str_dtype)
    d_type = chkf.create_dataset("dfa_type", shape=(), dtype=str_dtype)
    d_xx = chkf.create_dataset("dfa_xx", shape=(), dtype=np.float64)
    d_fxc = chkf.create_dataset("dfa_fxc", shape=data["fxc"].shape, dtype=np.float64)
    d_wgt = chkf.create_dataset("aim_weights", shape=data["wgt"].shape, dtype=np.float64)
    d_mocoef = chkf.create_dataset("mol_mocoef", shape=mocoef.shape, dtype=np.float64)
    d_moene = chkf.create_dataset("cdft_moene", shape=moene.shape, dtype=np.float64)
    d_moocc = chkf.create_dataset("cdft_moocc", shape=moocc.shape, dtype=np.float64)
    d_nocc = chkf.create_dataset("cdft_nocc", shape=np.shape(nocc), dtype=np.int32)
    d_nvir = chkf.create_dataset("cdft_nvir", shape=np.shape(nvir), dtype=np.int32)
    d_degocc = chkf.create_dataset("cdft_degocc", shape=degocc.shape, dtype=np.float64)
    d_degvir = chkf.create_dataset("cdft_degvir", shape=degvir.shape, dtype=np.float64)

    if rank == 0:
        d_geom[...] = data["geom"]
        d_atoms[...] = data["atoms"]
        d_wfntyp[()] = data["wfntyp"]
        d_aoval[...] = data["aoval"]
        d_mocoef[...] = mocoef
        d_coords[...] = data["coords"]
        d_weights[...] = data["weights"]
        d_xc[...] = dfa[0] if dfa[1] is None else [dfa[0], dfa[1]]
        d_type[()] = dfa[2]
        d_xx[()] = dfa[3]
        d_fxc[...] = data["fxc"]
        d_wgt[...] = data["wgt"]
        d_moene[...] = moene
        d_moocc[...] = moocc
        d_nocc[...] = nocc
        d_nvir[...] = nvir
        d_degocc[...] = degocc
        d_degvir[...] = degvir

    comm.Barrier()
    chkf.close()

    return 0

def eval_acdft(mf, dfa, filename, part='Hirshfeld'): # dfa = exchange, correlation, dft_type, alpha

    # init chk file
    erifile = filename[:-4]+".h5"
    chkf = h5py.File(erifile, 'w', driver="mpio", comm=comm)
    chkf.close()

    wfn_info(erifile, mf, dfa, part)
    

    # compute matrices
    print("Starting to compute CDFT matrices...")
    cdmft_kernel(mf.mol, coords, weights, wgt, fxc, dfa[3], erifile,
               moene_a, moene_b, mocoef_a, mocoef_b,
               nocc_a, nvir_a, nocc_b, nvir_b,
               degocc_a, degvir_a, degocc_b, degvir_b, memlimt=4000)

    lrf = cdft_kernel(erifile, wfntyp)


    return lrf


        
    




