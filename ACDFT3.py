from pyscf import scf,gto,dft,ao2mo
from scipy.linalg import pinv
from numba import njit, prange
import numpy as np
import pylibxc
import ACDMFT
import AIM


def gen_2dgrids(x1, y1, x2, y2, zshift=0, zmax=2, nxy=60, nz=60, extend=True):
    '''
    Generate 2D grids in a plane, by giving two points (x1, y1) and (x2, y2) with tuneable z value.
    '''
    k = (y2 - y1) / (x2 - x1)
    b = y1 - k * x1
    if extend is True:
        mx = abs((x2 - x1) / 2)
        if x2 > x1:
            x2 = x2 + mx
            x1 = x1 - mx
        if x2 < x1:
            x2 = x2 - mx
            x1 = x1 + mx

    z = np.linspace(zshift, zmax, nz)
    x = np.linspace(x1, x2, nxy)
    y = k * x + b

    coords2 = np.zeros((nxy * nz, 3))
    for i in range(nz):
        for j in range(nxy):
            coords2[i * nxy + j, :] = [x[j], y[j], z[i]]
    weights2 = np.ones((nxy * nz))
    # weights2 = weights2 / np.sum(weights2)
    return coords2, weights2



def tranform_fxc_gga(ret, rho):
    '''
    To transform Libxc outputs of GGA functionals into f_xc tensor
    input: (1) Libxc ouputs dictionary
           (2) density on grids with shape [4, N] where 4 stands for [rho, rho_x, rho_y, rho_z]
    return: (1) f_xc tensor on grids with shape [N, 4, 4] where 4 stands for [\partial\rho, \partial\nabla_x\rho, \partial\nabla_y\rho, \partial\nabla_z\rho]
    '''
    fxc = np.zeros((4, 4, rho.shape[-1]))
    fg = ret['vsigma'].T
    frr = ret['v2rho2'].T
    frg = ret['v2rhosigma'].T
    fgg = ret['v2sigma2'].T

    fxc[0,0] = frr
    i3 = np.arange(3)
    qgg = 4 * fgg * rho[1:4] * rho[1:4,None]
    qgg[i3,i3] += fg*2
    fxc[1:4,1:4] = qgg
    fxc[0,1:4] = fxc[1:4,0] = 2 * frg * rho[1:4]
    return fxc.transpose(2,0,1)

    # fxc = np.zeros((rho.shape[-1], 4, 4))
    # fg = ret['vsigma'].T
    # frr = ret['v2rho2'].T
    # frg = ret['v2rhosigma'].T
    # fgg = ret['v2sigma2'].T

    # fxc[:,0,0] = frr
    # i3 = np.arange(3)
    # qgg = 4 * fgg * rho[1:4] * rho[1:4,None]
    # qgg[i3,i3] += fg*2
    # fxc[:,1:4,1:4] = qgg.transpose(2,0,1)
    # fxc[:,0,1:4] = fxc[:,1:4,0] = (2 * frg * rho[1:4]).transpose(1,0)
    # return fxc

def eval_fxc(rho, sigma, exchange, correlation, dfa_type):
    '''
    Return the fxc kernel for given functional according to the given evaluation level
    dft_type: "LDA" or "GGA"
    eval_level: "LDA" or "None" (default)
    *** up to now only support GGA with manually attuned LDA
    '''
    inp = {}
    if dfa_type == "LDA":
        inp["rho"] = rho
        func = pylibxc.LibXCFunctional(exchange, "unpolarized")
        ret = func.compute(inp, do_exc=False, do_vxc=True, do_fxc=True, do_kxc=False, do_lxc=False)
        fxc = ret['v2rho2'].flatten()
        if correlation is not None:
            func = pylibxc.LibXCFunctional(correlation, "unpolarized")
            ret = func.compute(inp, do_exc=False, do_vxc=True, do_fxc=True, do_kxc=False, do_lxc=False)
            fxc += ret['v2rho2'].flatten()
    if dfa_type == "GGA":
        inp["rho"] = rho[0,:]
        inp["sigma"] = sigma
        func = pylibxc.LibXCFunctional(exchange, "unpolarized")
        ret = func.compute(inp, do_exc=False, do_vxc=True, do_fxc=True, do_kxc=False, do_lxc=False)
        fxc = tranform_fxc_gga(ret, rho)
        if correlation is not None:
            func = pylibxc.LibXCFunctional(correlation, "unpolarized")
            ret = func.compute(inp, do_exc=False, do_vxc=True, do_fxc=True, do_kxc=False, do_lxc=False)
            fxc += tranform_fxc_gga(ret, rho)
    return fxc

def del_overlap(aoval, mocoef):
    '''
    Calculate the gradient of molecular orbital overlap $$\nabla[\phi_i(\vec{r})\phi_j(\vec{r})]$$
    input: (1) AO values on grids with shape [4, N, AO]
           (2) Molecular orbital coefficients with shape [AO, MO]
    return: (1) The gradient of molecular orbital overlap with shape [N, MO, MO, 3] where 3 stands for [\nabla_x, \nabla_y, \nabla_z]
    '''
    nmo = mocoef.shape[0]
    ngp = aoval.shape[1]
    moval = np.dot(aoval[0,:,:], mocoef)
    delx = np.dot(aoval[1,:,:], mocoef)
    dely = np.dot(aoval[2,:,:], mocoef)
    delz = np.dot(aoval[3,:,:], mocoef)

    gradmo = np.zeros((ngp, nmo, nmo, 3))
    for i in range(nmo):
       for j in range(nmo):
              gradmo[:,i,j,0] = delx[:,i] * moval[:,j] + delx[:,j] * moval[:,i]
              gradmo[:,i,j,1] = dely[:,i] * moval[:,j] + dely[:,j] * moval[:,i]
              gradmo[:,i,j,2] = delz[:,i] * moval[:,j] + delz[:,j] * moval[:,i]
    return gradmo

def get_degeneracy(moene, nocc, nmo, th = 1e-4):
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

def deg_mat_kernel(mat_cp, nocc, nvir, alpha, degh, degl):
    # HOMO (ff|pq) - (fp|fq)
    arr_h = np.zeros((nocc + nvir, nocc + nvir))
    arr_h_exx = np.zeros((nocc + nvir, nocc + nvir))
    for i in range(degh):
        arr_h += mat_cp[nocc-1-i, nocc-1-i, :, :]
        arr_h_exx += 4 * mat_cp[nocc-1-i, nocc-1-i, :, :]
        arr_h_exx -= 2 * alpha * mat_cp[nocc-1-i, :, nocc-1-i, :]
    # LUMO (ff|pq) - (fp|fq)
    arr_l = np.zeros((nocc + nvir, nocc + nvir))
    arr_l_exx = np.zeros((nocc + nvir, nocc + nvir))
    for i in range(degl):
        arr_l += mat_cp[nocc+i, nocc+i, :, :]
        arr_l_exx += 4 * mat_cp[nocc+i, nocc+i, :, :]
        arr_l_exx -= 2 * alpha * mat_cp[nocc+i, :, nocc+i, :]
    # Stack for mat_ff
    mat_ff_exx = np.stack((arr_h_exx, arr_l_exx))
    mat_ff = np.stack((arr_h, arr_l))
    # HOMO (ff|ff)
    arr_h = 0
    for i in range(degh):
        arr_h += mat_cp[nocc-1-i,nocc-1-i,nocc-1-i,nocc-1-i]
    # LUMO (ff|ff)
    arr_l = 0
    for i in range(degl):
        arr_l += mat_cp[nocc+i,nocc+i,nocc+i,nocc+i]
    # Stack for mat_eta_ff
    mat_eta_ff = np.stack((arr_h, arr_l))
    # return mat_ff_exx[ff,jb] with coefficient, mat_ff[ff,jb] without coefficient, mat_eta_ff[ff,ff] without coefficient
    return mat_ff_exx[:, :nocc, nocc:], mat_ff[:, :nocc, nocc:], mat_eta_ff

def eta_kxx(fmat, kxx):
    eta_xx = np.array([0.0, 0.0])
    # for open- and closed-shell systems the coefficient is 1 and 1/2, respectively
    # but since we are using spin-Fukui matrix which is half of the spatial form, therefore the coefficient reduces to 1.
    eta_xx[0] = -np.einsum('ij,ij->', fmat[0], kxx[0])
    eta_xx[1] = -np.einsum('ij,ij->', fmat[1], kxx[1])
    return eta_xx

def mat_kernel(mol, mocoef, moene, moval, gradmo, fxc, alpha, weights, nocc, nvir, degh, degl):
    # Coupled-perturbed, Fukui and Hardness M matrix:
    # mat_cp, mat_ff, mat_eta_ff, mat_eta_jb
    mat_cp = ao2mo.kernel(mol, mocoef, compact=False)
    # mat_cp[pq,rs] including: int2e
    mat_cp = np.reshape(mat_cp, (nocc + nvir, nocc + nvir, nocc + nvir, nocc + nvir))
    # mat_ff[ff,jb] and mat_eta_ff[ff,ff] including: int2e
    mat_ff, mat_eta_jb, mat_eta_ff = deg_mat_kernel(mat_cp, nocc, nvir, alpha, degh, degl)
    # mat_eta_jb = mat_ff / 4 (For pure Kohn-Sham DFT functionals: division has been done in deg_mat_kernel)
    # handle matrix for different cases of DFA: mat_cp, mat_ff, mat_eta_ff and mat_eta_jb
    # Fukui function M matrix
    mat_ff = Addfxc_mat_ff(mat_ff, moval, gradmo, nocc, nvir, fxc, weights, degh, degl, ffjb=True)
    # Hardness M matrix mat_eta_ff
    mat_eta_ff = Addfxc_mat_eta(mat_eta_ff, moval, gradmo, fxc, weights, nocc, degh, degl) 
    # hybrid functional
    if alpha != 0:
        # exact exchange contribution to eta
        k_xx = np.stack((mat_cp[nocc-1, :, nocc-1, :],mat_cp[nocc, :, nocc, :]))
        # Hardness M matrix mat_eta_jb
        mat_eta_jb = Addfxc_mat_ff(4 * mat_eta_jb, moval, gradmo, nocc, nvir, fxc, weights, degh, degl, ffjb=True) / 4
        # mat_cp matrix
        mat_cp = 4 * mat_cp - alpha * mat_cp.transpose(0, 3, 2, 1) - alpha * mat_cp.transpose(0, 2, 1, 3)
        mat_cp = np.reshape(mat_cp[:nocc,nocc:,:nocc,nocc:], (nocc * nvir, nocc * nvir))
        # upper triangle of the M matrix
        mat_cp = mat_cp[np.triu_indices(nocc * nvir, k=0)]
        mat_cp = Addfxc_mat_cp(mat_cp, moene, moval, gradmo, nocc, nvir, fxc, weights, iajb=True)
        # return the upper triangle to square matrix
        mat_cp = triu2squa(mat_cp, nocc * nvir)
        # Inverse of coupled-perturbed M matrix
        mat_cp=np.linalg.pinv(mat_cp)
        # Fukui matrix (with averaging) and exact exchange contribution to eta
        fmat = ACDMFT.fukui_matrix(mat_cp, mat_ff, nocc, nvir, degh, degl)
        eta_xx = eta_kxx(fmat, k_xx)
        eta_xx = eta_xx.tolist()
        eta_xx.append(fmat)
    # pure functional
    else:
        mat_cp = 4 * mat_cp[:nocc,nocc:,:nocc,nocc:]
        mat_cp = np.reshape(mat_cp, (nocc * nvir, nocc * nvir))
        # upper triangle of the M matrix
        mat_cp = mat_cp[np.triu_indices(nocc * nvir, k=0)]
        mat_cp = Addfxc_mat_cp(mat_cp, moene, moval, gradmo, nocc, nvir, fxc, weights, iajb=True)
        # return the upper triangle to square matrix
        mat_cp = triu2squa(mat_cp, nocc * nvir)
        np.save('mat_cp.npy', mat_cp.reshape(nocc, nvir, nocc, nvir))
        # Inverse of coupled-perturbed M matrix
        mat_cp=np.linalg.pinv(mat_cp)
        # Hardness M matrix mat_eta_jb
        mat_eta_jb = mat_ff / 4
        # Fukui matrix
        fmat = ACDMFT.fukui_matrix(mat_cp, mat_ff, nocc, nvir, degh, degl)
        eta_xx = [0.0, 0.0, fmat]
    return eta_xx, mat_cp, mat_ff, mat_eta_ff, mat_eta_jb

@njit(parallel = True)
def Numint_fxc_gga(npts, fxc, gradmo, moval, weights, i, a, j, b):
    # GGA contribution
    vals = np.zeros((npts))
    for g in prange(npts):
        # GGA density-gradient correction
        vals[g] += np.dot(fxc[g,0,1:4], gradmo[g,j,b,:]) * moval[g,i] * moval[g,a] * weights[g]
        vals[g] += np.dot(fxc[g,0,1:4], gradmo[g,i,a,:]) * moval[g,j] * moval[g,b] * weights[g]
        # GGA gradient-gradient correction
        vals[g] += np.dot(np.dot(fxc[g,1:4,1:4], gradmo[g,i,a,:]), gradmo[g,j,b,:]) * weights[g]
    return np.sum(vals)

@njit
def mat2d_x2ij(t, ncol):
    '''
    Give a 1d index of a 2d matrix, return the 2d index
    (All index starts from 0 and the matrix is in row-major order)
    input: index t, number of columns of the 2d matrix ncol
    output: 2d index i, j
    '''
    i, j = 0, 0
    while t >= ncol:
        t -= ncol
        i += 1
    j = t
    return i, j

@njit
def utrim_x2pqrs(x, p, q):
    '''
    Give a 1d index of an upper triangle matrix
    first return its 2d index (pq, rs) in the upper triangle matrix m, n
    then return the 2d index in the full matrix i, j, k, l
    (All index starts from 0 and the matrix is in row-major order)
    input: index x
           row and column number of the first nested dimension of the upper triangle matrix p, q
    output: (in the fly) 2d index (pq, rs) in the upper triangle matrix m, n
            2d index i, j, k, l in the full 4d matrix
    '''
    length = p * q
    if x < length:
        m, n = 0, x
    if x >= length:
        m, n = 0, 0
        len_tmp = length
        while x >= len_tmp:
            x -= len_tmp
            len_tmp -= 1
            m += 1
        n = x + m
    m, n = int(m), int(n)
    i, j = mat2d_x2ij(m, q)
    k, l = mat2d_x2ij(n, q)
    return i, j, k, l

@njit(parallel = True)
def Addfxc_mat_cp(triu_cp, moene, moval, gradmo, nocc, nvir, fxc, weights, iajb=True):
    if iajb is True:
        shift = nocc
    else:
        shift = 0

    for k in prange(len(triu_cp)):
        i, a, j, b = utrim_x2pqrs(k, nocc, nvir)
        a += shift
        b += shift

        if fxc.ndim == 1: # LDA functionals
            triu_cp[k] += 4 * np.sum(moval[:,i] * moval[:,a] * moval[:,j] * moval[:,b] * fxc * weights)

        if fxc.ndim == 3: # GGA functionals (non-LDA functional only support till GGA)
            # LDA contribution
            triu_cp[k] += 4 * np.sum(moval[:,i] * moval[:,a] * moval[:,j] * moval[:,b] * fxc[:,0,0] * weights)
            # GGA contribution
            triu_cp[k] += 4 * Numint_fxc_gga(weights.shape[0], fxc, gradmo, moval, weights, i, a, j, b)

        # Independent partical contribution (IPA)
        if i == j and a == b:
            triu_cp[k] += moene[a] - moene[i]
    return triu_cp

@njit(parallel = True)
def Addfxc_mat_ff(mat_ff, moval, gradmo, nocc, nvir, fxc, weights, degh, degl, ffjb=True):
    if ffjb is True:
        shift = nocc
        range1 = nocc
        range2 = nvir
    if ffjb is False:
        shift = 0
        range1 = nocc + nvir
        range2 = nocc + nvir
    for i in prange(range1):
        for a in range(range2):
            for d in range(degh):
                if fxc.ndim == 1: # LDA functionals
                    mat_ff[0,i,a] += 4 * np.sum(moval[:,nocc-1-d] * moval[:,nocc-1-d] * moval[:,i] * moval[:,a+shift] * fxc * weights)
                
                if fxc.ndim == 3: # GGA functionals (non-LDA functional only support till GGA)
                    # LDA contribution
                    mat_ff[0,i,a] += 4 * np.sum(moval[:,nocc-1-d] * moval[:,nocc-1-d] * moval[:,i] * moval[:,a+shift] * fxc[:,0,0] * weights)
                    # GGA contribution
                    mat_ff[0,i,a] += 4 * Numint_fxc_gga(weights.shape[0], fxc, gradmo, moval, weights, i, a+shift, nocc-1-d, nocc-1-d)

            for d in range(degl):
                if fxc.ndim == 1: # LDA functionals
                    mat_ff[1,i,a] += 4 * np.sum(moval[:,nocc+d] * moval[:,nocc+d] * moval[:,i] * moval[:,a+shift] * fxc * weights)

                if fxc.ndim == 3: # GGA functionals (non-LDA functional only support till GGA)
                    # LDA contribution
                    mat_ff[1,i,a] += 4 * np.sum(moval[:,nocc+d] * moval[:,nocc+d] * moval[:,i] * moval[:,a+shift] * fxc[:,0,0] * weights)
                    # GGA contribution
                    mat_ff[1,i,a] += 4 * Numint_fxc_gga(weights.shape[0], fxc, gradmo, moval, weights, i, a+shift, nocc+d, nocc+d)

    mat_ff[0] /= degh
    mat_ff[1] /= degl
    return mat_ff

# @njit(parallel = True)
def Addfxc_mat_eta(mat_eta_ff, moval, gradmo, fxc, weights, nocc, degh, degl):
    # mat_eta_jb = mat_ff / 4 (For pure Kohn-Sham DFT functionals)

    print(mat_eta_ff)
    for d in range(degh):
        if fxc.ndim == 1: # LDA functionals
            mat_eta_ff[0] += np.sum(moval[:,nocc-1-d] * moval[:,nocc-1-d] * moval[:,nocc-1-d] * moval[:,nocc-1-d] * fxc * weights)
            print("mat_eta_ff_0", np.sum(moval[:,nocc-1-d] * moval[:,nocc-1-d] * moval[:,nocc-1-d] * moval[:,nocc-1-d] * fxc * weights))
        if fxc.ndim == 3: # GGA functionals (non-LDA functional only support till GGA)
            # LDA contribution
            mat_eta_ff[0] += np.sum(moval[:,nocc-1-d] * moval[:,nocc-1-d] * moval[:,nocc-1-d] * moval[:,nocc-1-d] * fxc[:,0,0] * weights)
            # GGA contribution
            mat_eta_ff[0] += Numint_fxc_gga(weights.shape[0], fxc, gradmo, moval, weights, nocc-1-d, nocc-1-d, nocc-1-d, nocc-1-d)

    for d in range(degl):
        if fxc.ndim == 1: # LDA functionals
            mat_eta_ff[1] += np.sum(moval[:,nocc+d] * moval[:,nocc+d] * moval[:,nocc+d] * moval[:,nocc+d] * fxc * weights)
            print("mat_eta_ff_1", np.sum(moval[:,nocc+d] * moval[:,nocc+d] * moval[:,nocc+d] * moval[:,nocc+d] * fxc * weights))
        if fxc.ndim == 3: # GGA functionals (non-LDA functional only support till GGA)
            # LDA contribution
            mat_eta_ff[1] += np.sum(moval[:,nocc+d] * moval[:,nocc+d] * moval[:,nocc+d] * moval[:,nocc+d] * fxc[:,0,0] * weights)
            # GGA contribution
            mat_eta_ff[1] += Numint_fxc_gga(weights.shape[0], fxc, gradmo, moval, weights, nocc+d, nocc+d, nocc+d, nocc+d)
            
    mat_eta_ff[0] /= degh
    mat_eta_ff[1] /= degl

    print("mat_eta_ff_final", mat_eta_ff)
    return mat_eta_ff

def triu2squa(triu1d, size):
    mat_squa = np.zeros((size, size))
    mat_squa[np.triu_indices(size, k = 0)] = triu1d
    mat_squa = mat_squa + np.tril(mat_squa.T, k = -1)
    return mat_squa

@njit(parallel = True)
def getAOM(natm, nocc, nvir, moval, weights, wgt, degh, degl):
    ffaom = np.zeros((natm, 2))
    aom = np.zeros((nocc, nvir, natm))
    for k in prange(natm):
        for d in range(degh):
            ffaom[k,0] += np.sum((moval[:,nocc-1-d]**2) * weights * wgt[:,k])
        for d in range(degl):
            ffaom[k,1] += np.sum((moval[:,nocc+d]**2) * weights * wgt[:,k])
        for i in range(nocc):
            for j in range(nvir):
                aom[i,j,k] = np.sum(moval[:,i] * moval[:,j+nocc] * weights * wgt[:,k])

    ffaom[:,0] /= degh
    ffaom[:,1] /= degl
    return aom, ffaom

@njit(parallel = True)
def getAOM_aofull(natm, nmo, aoval, weights, wgt):
    aom = np.zeros((natm, nmo, nmo))
    for k in prange(natm):
        for i in range(nmo):
            for j in range(nmo):
                aom[k,i,j] = np.sum(aoval[:,i] * aoval[:,j] * weights * wgt[:,k])
    return aom

@njit(parallel = True)
def N0V2(x, y, nocc, nvir, mat_cp, aom):
    '''
    Atom-Condensed Linear Response Function (CLRF) of atom (index) x and y
    '''
    clrf = 0.0
    for i in prange(nocc):
        for a in range(nvir):
            for j in range(nocc):
                for b in range(nvir):
                    m = i * nvir + a
                    n = j * nvir + b
                    clrf += -4 * mat_cp[m,n] * aom[i,a,x] * aom[j,b,y]
    return clrf

def get_CLRF(natm, nocc, nvir, mat_cp, aom):
    '''
    Condensed Linear Response Function (CLRF)
    '''
    clrf = np.zeros((natm,natm))
    for i in range(natm):
        for j in range(natm):
            clrf[i,j] = N0V2(i, j, nocc, nvir, mat_cp, aom)
    return clrf

@njit(parallel = True)
def N1V1(x, nocc, nvir, mat_cp, mat_ff, ffaom, aom):
    '''
    Atom-Condensed Fukui Function of atom (index) x
    '''
    tmp = np.zeros((2))
    for i in prange(nocc):
       for a in range(nvir):
           for j in range(nocc):
              for b in range(nvir):
                  m = i * nvir + a
                  n = j * nvir + b
                  tmp += mat_cp[m,n] * mat_ff[:,i,a] * aom[j,b,x]
    return ffaom[x] - tmp

def get_CFFM(natm, nocc, nvir, ffaom, mat_cp, mat_ff, aom):
    '''
    Atom-Condensed Fukui Function Matrix (CFFM)
    '''
    cffm = np.zeros((natm,2))
    for i in range(natm):
        cffm[i] = N1V1(i, nocc, nvir, mat_cp, mat_ff, ffaom, aom)
    return cffm

@njit(parallel = True)
def N2V0(nocc, nvir, mat_cp, mat_ff, mat_eta_ff, mat_eta_jb):
    '''
    Hardness of the system
    '''
    tmp = np.zeros((2))
    for i in prange(nocc):
       for a in range(nvir):
           for j in range(nocc):
              for b in range(nvir):
                  m = i * nvir + a
                  n = j * nvir + b
                  tmp += mat_cp[m,n] * mat_ff[:,i,a] * mat_eta_jb[:,j,b]
    return mat_eta_ff - tmp

##### Start: Third order CDFT #####
# def N0V3_simple(x, y, z, nocc, nvir, mat_cp, aom, bcaom):
#     '''
#     Atom-Condensed Linear Response Function (CLRF) of atom (index) x and y
#     '''
#     u_v2 = np.einsum('iajb, ia -> jb', mat_cp.reshape(nocc,nvir,nocc,nvir), aom[:,:,y])
#     u_v3 = np.einsum('iajc, ia -> jc', mat_cp.reshape(nocc,nvir,nocc,nvir), aom[:,:,z])
#     u_bc = np.einsum('jb, jc -> bc', u_v2, u_v3)
#     cnrf = 2 * np.einsum('bc, bc -> ', u_bc, bcaom[:,:,x])
#     return cnrf

# def get_CNRF_simple(natm, nocc, nvir, mat_cp, aom, bcaom):
#     '''
#     Condensed non-Linear Response Function (CLRF)
#     '''
#     cnrf = np.zeros((natm,natm,natm))
#     for i in range(natm):
#         for j in range(natm):
#             for k in range(natm):
#                 cnrf[i,j,k] = N0V3_simple(i, j, k, nocc, nvir, mat_cp, aom, bcaom)
#     return cnrf

# cnrf = get_CNRF_simple(mol.natm, nocc, nvir, mat_cp, aom, bcaom)
# for i in range(mol.natm):
#     np.savetxt("_cnrf_"+str(i)+".txt", cnrf[i])
##### End: Third order CDFT #####

def GrandCanonical(natom, nocc, moene, eta, cffm, clrf):
    eta = np.append(eta, (moene[nocc] - moene[nocc - 1]) / 2)
    softness = np.zeros((3))
    for i in range(3):
        softness[i] = 1 / eta[i]
    clsm = np.zeros((natom, 4))
    clsm[:,0] = cffm[:,0] * softness[0]
    clsm[:,1] = cffm[:,1] * softness[1]
    clsm[:,2] = cffm[:,0] * softness[2]
    clsm[:,3] = cffm[:,1] * softness[2]
    cskm = np.zeros((4, natom, natom))
    for i in range(natom):
        for j in range(natom):
            cskm[0,i,j] = cffm[i,0] * cffm[j,0] / eta[0] - clrf[i,j]
            cskm[1,i,j] = cffm[i,1] * cffm[j,1] / eta[1] - clrf[i,j]
            cskm[2,i,j] = cffm[i,0] * cffm[j,0] / eta[2] - clrf[i,j]
            cskm[3,i,j] = cffm[i,1] * cffm[j,1] / eta[2] - clrf[i,j]
    return eta, softness, clsm, cskm

def write_output(filename, mol, nmo, nocc, nvir, moene, clrf, cffm, eta, degh, degl, fmat, mat_eta_ff = None, ffaom = None):
    '''
    Transform the Carnonical ensemble to generate the Grand Carnonical ensemble results,
    and print out those information in an output file.
    eta/softness: HOMO, LUMO, Finite
    cffm: HOMO, LUMO
    clsm: HOMO, LUMO, Finite(HOMO), Finite(LUMO)
    clrf: Leading dimension one
    cskm: HOMO, LUMO, Finite(HOMO), Finite(LUMO)
    '''
    eta, softness, clsm, cskm = GrandCanonical(mol.natm, nocc, moene, eta, cffm, clrf)
    # Write output file
    f=open(filename, "w")
    f.write("          Analytical Conceptual Density Functional Theory (ACDFT)\n")
    f.write("                                                     -- A Python software precursor\n")
    f.write("\n")
    f.write("\n")
    f.write("Summary of input system:\n")
    f.write("Number of atoms:             %5d\n" % mol.natm)
    f.write("Number of electrons:         %5d\n" % np.sum(mol.nelec))
    f.write("Number of orbitals:          %5d\n" % nmo)
    f.write("Number of occupied orbitals: %5d\n" % nocc)
    f.write("Number of virtual orbitals:  %5d\n" % nvir)
    f.write("HOMO degeneracy:             %5d\n" % degh)
    f.write("LUMO degeneracy:             %5d\n" % degl)
    f.write("\n")

    f.write("\n")
    f.write("Chemical potential (Mu) of the System\n")
    f.write("%26s  " % "(HOMO)mu-")
    f.write("%16s  " % "(LUMO)mu+")
    f.write("\n")
    f.write("%26.10lf  " % moene[nocc - 1])
    f.write("%16.10lf  " % moene[nocc])
    f.write("\n")

    f.write("\n")
    f.write("Hardness (Eta) / Softness (S) of the System\n")
    f.write("%26s  " % "eta")
    f.write("%16s  " % "softness")
    f.write("\n")
    f.write("%26.10lf  " % eta[2])
    f.write("%16.10lf  " % softness[2])
    f.write("\n")
    f.write("\n")
    f.write("%26s  " % "(HOMO)eta-")
    f.write("%16s  " % "(LUMO)eta+")
    f.write("\n")
    f.write("%26.10lf  " % eta[0])
    f.write("%16.10lf  " % eta[1])
    f.write("\n")
    f.write("\n")
    f.write("%26s  " % "(HOMO)S-")
    f.write("%16s  " % "(LUMO)S+")
    f.write("\n")
    f.write("%26.10lf  " % softness[0])
    f.write("%16.10lf  " % softness[1])
    f.write("\n")
    f.write("\n")
    if mat_eta_ff is not None:
        f.write("%26s  " % "(HOMO)mat_eta-")
        f.write("%16s  " % "(LUMO)mat_eta+")
        f.write("\n")
        f.write("%26.10lf  " % mat_eta_ff[0])
        f.write("%16.10lf  " % mat_eta_ff[1])
        f.write("\n")
        f.write("\n")

    f.write("\n")
    f.write("Atom-Condensed Fukui Function (CFFM) / Local Softness Matrix (CLSM)\n")
    f.write("%8s  " % "CFFM")
    f.write("%16s  " % "(HOMO)f-")
    f.write("%16s  " % "(LUMO)f+")
    f.write("%16s  " % "(HOMO)s-")
    f.write("%16s  " % "(LUMO)s+")
    f.write("%16s  " % "*(HOMO)s-") # Not using finite difference approximation
    f.write("%16s  " % "*(LUMO)s+") # Not using finite difference approximation
    if ffaom is not None:
        f.write("%16s  " % "(HOMO)ffaom-")
        f.write("%16s  " % "(LUMO)ffaom+")
    f.write("\n")
    for i in range(mol.natm):
        f.write("%8s  " % mol.atom_symbol(i))
        f.write("%16.10lf  " % cffm[i,0])
        f.write("%16.10lf  " % cffm[i,1])
        f.write("%16.10lf  " % clsm[i,2])
        f.write("%16.10lf  " % clsm[i,3])
        f.write("%16.10lf  " % clsm[i,0])
        f.write("%16.10lf  " % clsm[i,1])
        if ffaom is not None:
            f.write("%16.10lf  " % ffaom[i,0])
            f.write("%16.10lf  " % ffaom[i,1])
        f.write("\n")

    f.write("\n")
    f.write("Atom-Condensed Linear Response Function (CLRF)\n")
    f.write("%8s  " % "LRF")
    for i in range(mol.natm):
        f.write("%16s  " % mol.atom_symbol(i))
    f.write("\n")
    for i in range(mol.natm):
        f.write("%8s  " % mol.atom_symbol(i))
        for j in range(mol.natm):
            f.write("%16.10lf  " % clrf[i,j])
            if (j + 1) == mol.natm:
                f.write("\n")
    
    f.write("\n")
    f.write("Atom-Condensed (HOMO) Softness Kernel Matrix (HOMO-CSKM) with finite eta\n")
    f.write("%8s  " % "HOMO-CSKM")
    for i in range(mol.natm):
        f.write("%16s  " % mol.atom_symbol(i))
    f.write("\n")
    for i in range(mol.natm):
        f.write("%8s  " % mol.atom_symbol(i))
        for j in range(mol.natm):
            f.write("%16.10lf  " % cskm[2,i,j])
            if (j + 1) == mol.natm:
                f.write("\n")

    f.write("\n")
    f.write("Atom-Condensed (LUMO) Softness Kernel Matrix (LUMO-CSKM) with finite eta\n")
    f.write("%8s  " % "LUMO-CSKM")
    for i in range(mol.natm):
        f.write("%16s  " % mol.atom_symbol(i))
    f.write("\n")
    for i in range(mol.natm):
        f.write("%8s  " % mol.atom_symbol(i))
        for j in range(mol.natm):
            f.write("%16.10lf  " % cskm[3,i,j])
            if (j + 1) == mol.natm:
                f.write("\n")

    f.write("\n")
    f.write("Atom-Condensed (HOMO) Softness Kernel Matrix (HOMO-CSKM)\n")
    f.write("%8s  " % "HOMO-CSKM")
    for i in range(mol.natm):
        f.write("%16s  " % mol.atom_symbol(i))
    f.write("\n")
    for i in range(mol.natm):
        f.write("%8s  " % mol.atom_symbol(i))
        for j in range(mol.natm):
            f.write("%16.10lf  " % cskm[0,i,j])
            if (j + 1) == mol.natm:
                f.write("\n")

    f.write("\n")
    f.write("Atom-Condensed (LUMO) Softness Kernel Matrix (LUMO-CSKM)\n")
    f.write("%8s  " % "LUMO-CSKM")
    for i in range(mol.natm):
        f.write("%16s  " % mol.atom_symbol(i))
    f.write("\n")
    for i in range(mol.natm):
        f.write("%8s  " % mol.atom_symbol(i))
        for j in range(mol.natm):
            f.write("%16.10lf  " % cskm[1,i,j])
            if (j + 1) == mol.natm:
                f.write("\n")
    
    f.write("\n")
    f.write("Real HOMO Fukui matrix\n")
    for i in range(nmo):
        for j in range(nmo):
            f.write("%16.10lf  " % fmat[0,i,j])
            if (j + 1) == nmo:
                f.write("\n")

    f.write("\n")
    f.write("Real LUMO Fukui matrix\n")
    for i in range(nmo):
        for j in range(nmo):
            f.write("%16.10lf  " % fmat[1,i,j])
            if (j + 1) == nmo:
                f.write("\n")
    f.write("\n")
    f.close()

##### Start: Grid-based ACDFT for energetic study #####
@njit(parallel = True)
def getAOM_grid(npts, nocc, nvir, moval, degh, degl):
    ffaom = np.zeros((npts, 2))
    aom = np.zeros((nocc, nvir, npts))
    for k in prange(npts):
        for d in range(degh):
            ffaom[k,0] += moval[k,nocc-1-d]**2
        for d in range(degl):
            ffaom[k,1] += moval[k,nocc+d]**2
        for i in range(nocc):
            for j in range(nvir):
                aom[i,j,k] = moval[k,i] * moval[k,j+nocc]
    ffaom[:,0] /= degh
    ffaom[:,1] /= degl
    return aom, ffaom

def rho_r(mol, myrks, coords2):
    dm = myrks.make_rdm1()
    mocoef = myrks.mo_coeff
    aoval = dft.numint.eval_ao(mol, coords2)
    rho = dft.numint.eval_rho(mol, aoval, dm)
    moval = np.dot(aoval, mocoef)
    return rho, moval

@njit(parallel = True)
def v_ext_r(natom, atomchg, geom, coords):
    v_ext = np.zeros_like(coords[:,0])
    for i in prange(len(v_ext)):
        for j in range(natom):
            r = np.sqrt(np.sum((coords[i] - geom[j])**2))
            v_ext[i] -= atomchg[j] / r
    return v_ext

@njit(parallel = True)
def N0V2_grid(npts, nocc, nvir, mat_cp, aom):
    '''
    Linear Response Function Matrix of given grids
    '''
    clrf = np.zeros((npts, npts))
    for p in prange(npts):
        for q in range(p, npts):
            for i in range(nocc):
                for a in range(nvir):
                    for j in range(nocc):
                        for b in range(nvir):
                            m = i * nvir + a
                            n = j * nvir + b
                            clrf[p,q] += -4 * mat_cp[m,n] * aom[i,a,p] * aom[j,b,q]
    return clrf + np.tril(clrf.T, k = -1)

@njit(parallel = True)
def N1V1_grid(npts, nocc, nvir, mat_cp, mat_ff, ffaom, aom):
    '''
    Fukui Function Matrix of given grids
    '''
    cffm = np.zeros((npts,2))
    for p in prange(npts):
        for i in range(nocc):
            for a in range(nvir):
                for j in range(nocc):
                    for b in range(nvir):
                        m = i * nvir + a
                        n = j * nvir + b
                        cffm[p] += mat_cp[m,n] * mat_ff[:,i,a] * aom[j,b,p]
        cffm[p] = ffaom[p] - cffm[p]
    return cffm

def energetic(v_ext, rho_r, cffm_r, clrf_rr, weights2):
    '''
    Integrating energetic contribution from CDFT Taylor expansion without coefficients
    '''
    rho = np.dot(rho_r, v_ext * weights2)
    fukui_minus = np.dot(cffm_r[:,0], v_ext * weights2)
    fukui_plus = np.dot(cffm_r[:,1], v_ext * weights2)
    chi = np.dot(np.dot(clrf_rr, v_ext * weights2), v_ext * weights2)
    return rho, fukui_minus, fukui_plus, chi

def etakern(eta, rho_r, f_r, chi_rr, weitghts2):
    '''
    integrating the energetic contribution of the hardness kernel without coefficients
    using the small matrix approximation where only the diagonal elements are considered
    '''
    # # real hardenss kernel
    # eta_rr = np.outer(f_r, f_r) / eta - chi_rr # s_rr
    # eta_rr = np.linalg.pinv(eta_rr) # eta_rr
    # ret = np.dot(np.dot(eta_rr, rho_r * weitghts2), rho_r * weitghts2)

    # SMA hardenss kernel
    eta_rr = f_r * f_r / eta - chi_rr.diagonal() # s_rr
    ret = np.sum((rho_r * weitghts2 * rho_r * weitghts2) / eta_rr)
    return ret

def cdft_eda(mol, myrks, nocc, nvir, eta, mat_cp, mat_ff, degh, degl, coords2, weights2, filename):
    '''
    Warrper function for grid-based ACDFT (CDFT-EDA)
    '''
    # gloable variables with finite difference mu and eta (length = 3)
    nel = mol.nelectron
    mu = np.array([myrks.mo_energy[nocc-1], myrks.mo_energy[nocc], (myrks.mo_energy[nocc-1] + myrks.mo_energy[nocc]) / 2])
    eta = np.append(eta, (myrks.mo_energy[nocc-1] - myrks.mo_energy[nocc]) / 2)
    # local and semi-local variables
    dens_r, moval = rho_r(mol, myrks, coords2)
    aom, ffaom = getAOM_grid(len(weights2), nocc, nvir, moval, degh, degl)
    v_ext = v_ext_r(mol.natm, mol.atom_charges(), mol.atom_coords(), coords2)
    cffm = N1V1_grid(len(weights2), nocc, nvir, mat_cp, mat_ff, ffaom, aom)
    clrf = N0V2_grid(len(weights2), nocc, nvir, mat_cp, aom)

    np.savetxt(filename[:-4]+"_v_ext.txt", v_ext, fmt = '%.20e')
    np.savetxt(filename[:-4]+"_rho_r.txt", dens_r, fmt = '%.20e')
    np.savetxt(filename[:-4]+"_cffm_r.txt", cffm, fmt = '%.20e')
    np.savetxt(filename[:-4]+"_clrf_rr.txt", clrf, fmt = '%.20e')

    print("integrating energetic contribution from CDFT Taylor expansion without coefficients")
    out = energetic(v_ext, dens_r, cffm, clrf, weights2)
    print("approximating the hardness kernel integration")
    eta_rr_minus = -0.5 * etakern(eta[0], dens_r, cffm[:,0], clrf, weights2)
    eta_rr_plus = -0.5 * etakern(eta[1], dens_r, cffm[:,1], clrf, weights2)
    with open(filename, 'a') as f:
        f.write('\n')
        f.write('CDFT energy decomposition (CDFT-EDA) results on grid2:\n')
        f.write('Note the hardness kernel is approximated by the small matrix approximation\n')
        f.write('SCF energy        = %.10lf\n' % myrks.e_tot)
        f.write('nuclear repulsion = %.10lf\n' % myrks.energy_nuc())
        f.write('electronic energy = %.10lf\n' % myrks.energy_elec()[0])
        f.write('1. Canonical Ensemble (CE):\n')
        f.write('e1n1       [mu-        ] [S] [E] = %.10lf\n' % (nel * mu[0]))
        f.write('e1n1       [mu+        ] [S] [E] = %.10lf\n' % (nel * mu[1]))
        f.write('e1v1       [rho(r)     ] [S] [E] = %.10lf\n' % (out[0]))
        f.write('e2n2       [eta-       ] [S] [E] = %.10lf\n' % (-0.5 * nel * nel * eta[0]))
        f.write('e2n2       [eta+       ] [S] [E] = %.10lf\n' % (-0.5 * nel * nel * eta[1]))
        f.write('e2n1v1     [f(r)-      ] [S] [E] = %.10lf\n' % (-nel * out[1]))
        f.write('e2n1v1     [f(r)+      ] [S] [E] = %.10lf\n' % (-nel * out[2]))
        f.write('e2v2       [chi(r,r)   ] [S] [E] = %.10lf\n' % (-0.5 * out[3]))
        f.write('2. Grand Canonical Ensemble (GCE):\n')
        f.write('Legendre   [mu- * N    ] [ ] [ ] = %.10lf\n' % (nel * mu[0]))
        f.write('Legendre   [mu+ * N    ] [ ] [ ] = %.10lf\n' % (nel * mu[1]))
        f.write('o1mu-1     [- N        ] [S] [ ] = %.10lf\n' % (-nel * mu[0]))
        f.write('o1mu+1     [- N        ] [S] [ ] = %.10lf\n' % (-nel * mu[1]))
        f.write('o1v1       [rho(r)     ] [S] [E] = %.10lf\n' % (out[0]))
        f.write('o2mu-2     [- S-       ] [S] [E] = %.10lf\n' % (0.5 * mu[0] * mu[0] / eta[0]))
        f.write('o2mu+2     [- S+       ] [S] [E] = %.10lf\n' % (0.5 * mu[1] * mu[1] / eta[1]))
        f.write('o2mu-1v1   [s(r)-      ] [S] [E] = %.10lf\n' % (-mu[0] * out[1] / eta[0]))
        f.write('o2mu+1v1   [s(r)+      ] [S] [E] = %.10lf\n' % (-mu[1] * out[2] / eta[1]))
        f.write('o2v2       [- s(r,r)-  ] [S] [E] = %.10lf\n' % (0.5 * out[1] * out[1] / eta[0] - out[3]))
        f.write('o2v2       [- s(r,r)+  ] [S] [E] = %.10lf\n' % (0.5 * out[2] * out[2] / eta[1] - out[3]))
        f.write('3. Isomorphic Ensemble (IE):\n')
        f.write('Legendre   [rho(r)     ] [ ] [ ] = %.10lf\n' % (out[0]))
        f.write('f1rho1     [mu- - v(r) ] [ ] [ ] = %.10lf\n' % (nel * mu[0] - out[0]))
        f.write('           [mu-        ] [S] [E] = %.10lf\n' % (nel * mu[0]))
        f.write('           [- rho(r)   ] [S] [ ] = %.10lf\n' % (-out[0]))
        f.write('f1rho1     [mu+ - v(r) ] [ ] [ ] = %.10lf\n' % (nel * mu[1] - out[0]))
        f.write('           [mu+        ] [S] [E] = %.10lf\n' % (nel * mu[1]))
        f.write('           [- rho(r)   ] [S] [ ] = %.10lf\n' % (-out[0]))
        f.write('f2rho2     [eta(r,r)-  ] [S] [E] = %.10lf\n' % (eta_rr_minus))
        f.write('f2rho2     [eta(r,r)+  ] [S] [E] = %.10lf\n' % (eta_rr_plus))
        f.write('4. Grand Isomorphic Ensemble (GIE):\n')
        f.write('Legendre   [mu- * N    ] [ ] [E] = %.10lf\n' % (nel * mu[0]))
        f.write('Legendre   [mu+ * N    ] [ ] [E] = %.10lf\n' % (nel * mu[1]))
        f.write('Legendre   [rho(r)     ] [ ] [ ] = %.10lf\n' % (out[0]))
        f.write('r1mu-1     [- N        ] [ ] [ ] = %.10lf\n' % (-nel * mu[0]))
        f.write('r1mu+1     [- N        ] [ ] [ ] = %.10lf\n' % (-nel * mu[1]))
        f.write('r1rho1     [rho(r)     ] [S] [ ] = %.10lf\n' % (-out[0]))
        f.write('r2mu-1rho1 [- 1        ] [ ] [ ] = %.10lf\n' % (nel * mu[0]))
        f.write('r2mu+1rho1 [- 1        ] [ ] [ ] = %.10lf\n' % (nel * mu[1]))
        f.write('r2rho2     [eta(r,r)-  ] [S] [E] = %.10lf\n' % (eta_rr_minus))
        f.write('r2rho2     [eta(r,r)+  ] [S] [E] = %.10lf\n' % (eta_rr_plus))
        f.write('\n')
##### End: Grid-based ACDFT for energetic study #####

def condensed_cdft(mol, myrks, dft_type, exchange, correlation, alpha, filename, aim):
    coords = myrks.grids.coords
    weights = myrks.grids.weights
    moene = myrks.mo_energy
    nmo = myrks.mo_occ.size
    nocc = np.count_nonzero(myrks.mo_occ == 2.)
    nvir = np.count_nonzero(myrks.mo_occ == 0.)
    # Check degeneracy of HOMO and LUMO
    degh, degl = get_degeneracy(moene, nocc, nmo)
    # MO coefficient matrix (AO,MO)
    mocoef = myrks.mo_coeff 
    dm = myrks.make_rdm1()
    
    if aim == "Hirshfeld":
        wgt = AIM.Hirshfeld(myrks)
    if aim == "MBIS":
        wgt = AIM.MinBasIterStock(myrks)
    if aim == "AVH":
        data = np.load("avh_"+filename[:-4]+".npz") # e.g. avh_H2O.npz
        wgt = np.array(data["atweights"]).T
        coords = data['points']
        weights = data['weights']

    # AO value same as: aoval = mol.eval_gto("GTOval_sph", coords)
    if dft_type == "LDA":
        aoval = dft.numint.eval_ao(mol, coords, deriv=0)
        moval = np.dot(aoval, mocoef)
        rho = dft.numint.eval_rho(mol, aoval, dm, xctype=dft_type)
        # fxc kernel list
        fxc = eval_fxc(rho, None, exchange, correlation, dft_type)
        # Coupled-perturbed, Fukui and Hardness M matrix
        eta_xx, mat_cp, mat_ff, mat_eta_ff, mat_eta_jb = mat_kernel(mol, mocoef, moene, moval, None, fxc, alpha, weights, nocc, nvir, degh, degl)
    if dft_type == "GGA":
        aoval = dft.numint.eval_ao(mol, coords, deriv=1) 
        moval = np.dot(aoval[0], mocoef)
        rho = dft.numint.eval_rho(mol, aoval, dm, xctype=dft_type)
        sigma = rho[1,:]**2 + rho[2,:]**2 + rho[3,:]**2
        # --------- GGA for GGA --------- #
        # # Molecular orbital gradients
        # gradmo = del_overlap(aoval, mocoef)
        # # fxc kernel matrix
        # fxc = eval_fxc(rho, sigma, exchange, correlation, dft_type)
        # # Coupled-perturbed, Fukui and Hardness M matrix
        # eta_xx, mat_cp, mat_ff, mat_eta_ff, mat_eta_jb = mat_kernel(mol, mocoef, moene, moval, gradmo, fxc, alpha, weights, nocc, nvir, degh, degl)
        
        # --------- LDA for GGA --------- #
        fxc = eval_fxc(rho, sigma, exchange, correlation, dft_type)[:,0,0]
        eta_xx, mat_cp, mat_ff, mat_eta_ff, mat_eta_jb = mat_kernel(mol, mocoef, moene, moval, None, fxc, alpha, weights, nocc, nvir, degh, degl)

    np.save('mat_eta_jb.npy', mat_eta_jb)
    np.save('mat_eta_ff.npy', mat_eta_ff)
    # Atomic overlap matrix
    aom, ffaom = getAOM(mol.natm, nocc, nvir, moval, weights, wgt, degh, degl)
    # Atom-condensed linear response matrix
    clrf = get_CLRF(mol.natm, nocc, nvir, mat_cp, aom)
    # Atom-condensed Fukui function matrix
    cffm = get_CFFM(mol.natm, nocc, nvir, ffaom, mat_cp, mat_ff, aom)
    # Hardness of the system
    eta = N2V0(nocc, nvir, mat_cp, mat_ff, mat_eta_ff, mat_eta_jb)
    print("before correction:", eta)
    print("kxx correction:", eta_xx[:2])
    eta += np.array([eta_xx[:2]]).flatten() * alpha
    print("after correction:", eta)
    fmat = eta_xx[2]
    # Overwrite the aom matrix by full AO based aom matrix for CDMFT
    if dft_type == "LDA":
        aom = getAOM_aofull(mol.natm, nocc+nvir, aoval, weights, wgt)
    if dft_type == "GGA":
        aom = getAOM_aofull(mol.natm, nocc+nvir, aoval[0], weights, wgt)
    # Write output file
    # write_output(filename, mol, nmo, nocc, nvir, moene, clrf, cffm, eta, degh, degl, mat_eta_ff = mat_eta_ff, ffaom = ffaom)
    write_output(filename, mol, nmo, nocc, nvir, moene, clrf, cffm, eta, degh, degl, fmat)

    return nocc, nvir, eta, moval, rho, aom, mat_cp, mat_ff, degh, degl

def eval_acdft(mol, myrks, dft_type, exchange, correlation, alpha, filename, aim="Hirshfeld", coords2 = None, weights2 = None):
    
    print("ACDFT calculation with filename:", filename)
    print("ACDFT performing traditional CDFT computation...")
    nocc, nvir, eta, _, _, aomfull, mat_cp, mat_ff, degh, degl = condensed_cdft(mol, myrks, dft_type, exchange, correlation, alpha, filename, aim)

    print("ACDFT performing CDMFT computation...")
    ACDMFT.append_head_cdmft(filename)
    print("CDMFT computation under FMO/IPA approximation... passed")

    print("CDMFT computation with analytical precision...")
    cfmat, mayer1 = ACDMFT.cdmft_kernel(mol, myrks, mat_cp, mat_ff, aomfull, nocc, nvir, degh, degl)
    ACDMFT.append_cdmft(filename, mol.natm, cfmat, mayer1)

    if coords2 is not None and weights2 is not None:
        print("performing numerical CDFT functional expansion on grid2 (CDFT-EDA)...")
        cdft_eda(mol, myrks, nocc, nvir, eta, mat_cp, mat_ff, degh, degl, coords2, weights2, filename)
