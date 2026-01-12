import numpy as np
from pyscf import dft
import pylibxc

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

def eval_fxc(mf, exchange, correlation, dfa_type, spin='unpolarized'):
    # return eval_fxc_old(mf, exchange, correlation, dfa_type, spin)
    return eval_fxc_pyscf(mf, exchange, correlation, dfa_type, spin)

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

def eval_fxc_old(mf, exchange, correlation, dfa_type, spin='unpolarized'):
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




