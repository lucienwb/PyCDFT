import numpy as np
from numba import njit, prange

@njit
def delta(i, j):
    if i == j:
        return 1
    else:
        return 0

def get_aolist(mol):
    '''
    AO list used for Mulliken population
    '''
    aos = np.zeros((mol.nao_nr()))
    for i in range(mol.nao_nr()):
        aos[i] = int(mol.ao_labels()[i].split()[0])
    return aos

def get_bop(mol, aom, dm, ovlp, fmat):
    '''
    compute the Mayer bond order and bond order potential for closed-shell systems
    (1) Hilbert space (2) Fuzzy coordinate space
    '''
    # get PS and FS and AO list
    fs = np.zeros((2, mol.nao_nr(), mol.nao_nr()))
    ps = np.einsum('ut,tv->uv', dm, ovlp)
    fs[0] = np.einsum('ut,tv->uv', fmat[0], ovlp)
    fs[1] = np.einsum('ut,tv->uv', fmat[1], ovlp)
    aolist = get_aolist(mol)
    # Hilbert space
    bom_hbt = np.zeros((mol.natm, mol.natm)) # bond order matrix
    bop_hbt = np.zeros((2, mol.natm, mol.natm)) # bond order potential matrix for HOMO and LUMO
    for i in range(mol.natm):
        ni = np.where(aolist == i)[0]
        for j in range(mol.natm):
            nj = np.where(aolist == j)[0]
            # Mayer bond order
            bom_hbt[i, j]     = np.einsum('uv,vu->', ps[ni[:,None], nj]   , ps[nj[:,None], ni]   )
            # Mayer bond order potential (HOMO)
            bop_hbt[0, i, j]  = np.einsum('uv,vu->', fs[0, ni[:,None], nj], ps[nj[:,None], ni]   )
            bop_hbt[0, i, j] += np.einsum('uv,vu->', ps[ni[:,None], nj]   , fs[0, nj[:,None], ni])
            # Mayer bond order potential (LUMO)
            bop_hbt[1, i, j]  = np.einsum('uv,vu->', fs[1, ni[:,None], nj], ps[nj[:,None], ni]   )
            bop_hbt[1, i, j] += np.einsum('uv,vu->', ps[ni[:,None], nj]   , fs[1, nj[:,None], ni])
    # Fuzzy coordinate space
    bom_fuz = np.zeros((mol.natm, mol.natm)) # bond order matrix
    bop_fuz = np.zeros((2, mol.natm, mol.natm)) # bond order potential matrix for HOMO and LUMO
    for i in range(mol.natm):
        ps_i = np.einsum('ut,tv->uv', dm, aom[i])
        fs_i_0 = np.einsum('ut,tv->uv', fmat[0], aom[i])
        fs_i_1 = np.einsum('ut,tv->uv', fmat[1], aom[i])
        for j in range(mol.natm):
            ps_j = np.einsum('ut,tv->uv', dm, aom[j])
            fs_j_0 = np.einsum('ut,tv->uv', fmat[0], aom[j])
            fs_j_1 = np.einsum('ut,tv->uv', fmat[1], aom[j])
            # Mayer bond order
            bom_fuz[i, j]     = np.einsum('uv,vu->', ps_i, ps_j)
            # Mayer bond order potential (HOMO)
            bop_fuz[0, i, j]  = np.einsum('uv,vu->', fs_i_0, ps_j)
            bop_fuz[0, i, j] += np.einsum('uv,vu->', ps_i, fs_j_0)
            # Mayer bond order potential (LUMO)
            bop_fuz[1, i, j]  = np.einsum('uv,vu->', fs_i_1, ps_j)
            bop_fuz[1, i, j] += np.einsum('uv,vu->', ps_i, fs_j_1)
    return bom_hbt, bop_hbt, bom_fuz, bop_fuz

def get_psxs(mol, mf, lrm):
    '''
    ps and xs for Mayer bond order response study
    lrm: lrm in AO basis
    '''
    ovlp = mol.intor('int1e_ovlp')
    dm = mf.make_rdm1()
    ps = np.einsum('ut,tv->uv', dm, ovlp)
    xs = np.einsum('ikst,kj->ijst', lrm, ovlp)
    return ps, xs

def condense_bondres(mol, ps, xs):
    '''
    Mayer bond order response towards h_vu (in ao basis)
    return [atom, atom, AO, AO]
    '''
    bondres = np.zeros((mol.natm, mol.natm, mol.nao_nr(), mol.nao_nr()))
    nn = np.arange(mol.nao_nr())
    aolist = get_aolist(mol)
    for i in range(mol.natm):
        ni = np.where(aolist == i)[0]
        for j in range(mol.natm):
            nj = np.where(aolist == j)[0]
            bondres[i, j]  = np.einsum('uvkt,vu->kt', xs[ni[:,None,None,None],nj[None,:,None,None],nn[None,None,:,None],nn[None,None,None,:]], ps[nj[:,None], ni])
            bondres[i, j] += np.einsum('uv,vukt->kt', ps[ni[:,None], nj], xs[nj[:,None,None,None],ni[None,:,None,None],nn[None,None,:,None],nn[None,None,None,:]])
    return bondres

def dBdh_inv(dBdh, natm, nbas):
    dBdh = dBdh.transpose(0,2,1,3).reshape(natm * nbas, natm * nbas)
    dBdh = np.linalg.pinv(dBdh)
    dBdh = dBdh.reshape(natm, nbas, natm, nbas).transpose(0,2,1,3)
    return dBdh

def get_bondres(mol, mf, lrm):
    '''
    derivative of energy towards the Mayer bond order
    '''
    ps, xs = get_psxs(mol, mf, lrm)
    dBdh = condense_bondres(mol, ps, xs)
    dBdh = dBdh_inv(dBdh, mol.natm, mol.nao_nr())
    ret = np.einsum('abij,ij->ab', dBdh, np.diag(mf.mo_occ))
    return ret

def enebres_mat(mol, mf, lrm, bop):
    '''
    Energy response to the Mayer bond order
    '''
    nres0 = np.linalg.pinv(bop[0])
    nres1 = np.linalg.pinv(bop[1])
    bres = get_bondres(mol, mf, lrm)
    return nres0, nres1, bres

def condensed_lrm(lrm, mol):
    '''
    atom-condensed linear response matrix
    '''
    clrm = np.zeros((mol.natm, mol.natm, mol.natm, mol.natm))
    aolist = get_aolist(mol)
    for i in range(mol.natm):
        ni = np.where(aolist == i)[0]
        for j in range(mol.natm):
            nj = np.where(aolist == j)[0]
            for k in range(mol.natm):
                nk = np.where(aolist == k)[0]
                for l in range(mol.natm):
                    nl = np.where(aolist == l)[0]
                    clrm[i, j, k, l] += np.sum(lrm[ni[:,None,None,None],nj[None,:,None,None],nk[None,None,:,None],nl[None,None,None,:]]**2)
    return clrm

@njit(parallel=True)
def linres_matrix(mat_cp, nocc, nvir):
    '''
    linear response matrix in MO basis
    '''
    nmo = nocc + nvir
    lrm = np.zeros((nmo, nmo, nmo, nmo))
    for p in prange(nmo):
        for q in range(nmo):
            for r in range(nmo):
                for s in range(nmo):
                    for i in range(nocc):
                        ip = delta(i, p)
                        iq = delta(i, q)
                        for a in range(nvir):
                            ap = delta(a+nocc, p)
                            aq = delta(a+nocc, q)
                            m = i * nvir + a
                            for j in range(nocc):
                                jr = delta(j, r)
                                js = delta(j, s)
                                for b in range(nvir):
                                    br = delta(b+nocc, r)
                                    bs = delta(b+nocc, s)
                                    n = j * nvir + b
                                    nlrf_delta = (ip * aq * jr * bs + iq * ap * jr * bs + ip * aq * js * br + iq * ap * js * br) / 4
                                    lrm[p, q, r, s] += mat_cp[m, n] * nlrf_delta
    return lrm 

def lrm_AO(lrm, mocoef):
    '''
    MO to AO transformation
    '''
    ret = np.einsum('ua,vb,abcd->uvcd', mocoef, mocoef, lrm)
    # ret  = np.einsum('kc,td,uvcd->uvkt', mocoef, mocoef, tmp1)
    return ret

def fukui_matrix(mat_cp, mat_ff, nocc, nvir, degh, degl, mocoef=None):
    # MO based Fukui matrix (it is symmetric)
    # MO to AO transformation (to compute the U matrix)
    # Density matrix: P_AO = C P_MO C^T
    # Fukui matrix: F_AO = dC/dN P_MO C^T + C P_MO dC^T/dN + C F_MO C^T
    #               where dC/dN = C_um U_mi, U is asymmetric and U + U^T = 0
    #               it turns out that [dC/dN P_MO C^T] = [C P_MO dC^T/dN]^T for real orbitals
    # u = np.zeros((2, nmo, nmo))
    # for s in range(nmo):
    #     for t in range(nmo):
    #         for j in range(nocc):
    #             for b in range(nvir):
    #                 u[0, s, t] += jb0[j, b] * (delta(s, b+nocc) * delta(t, j) - delta(s, j) * delta(t, b+nocc)) / 2
    #                 u[1, s, t] += jb1[j, b] * (delta(s, b+nocc) * delta(t, j) - delta(s, j) * delta(t, b+nocc)) / 2
    nmo = nocc + nvir
    fmat = np.zeros((2, nmo, nmo))
    jb0 = -1 * np.einsum('iajb,ia->jb', mat_cp.reshape(nocc,nvir,nocc,nvir), mat_ff[0])
    jb1 = -1 * np.einsum('iajb,ia->jb', mat_cp.reshape(nocc,nvir,nocc,nvir), mat_ff[1])
    for s in range(nmo):
        for t in range(nmo):
            for j in range(nocc):
                for b in range(nvir):
                    fmat[0, s, t] += jb0[j, b] * (delta(s, j) * delta(t, b+nocc) + delta(s, b+nocc) * delta(t, j)) / 2
                    fmat[1, s, t] += jb1[j, b] * (delta(s, j) * delta(t, b+nocc) + delta(s, b+nocc) * delta(t, j)) / 2

    for i in range(degh):
        fmat[0, nocc-1-i, nocc-1-i] += 1 / degh
    for i in range(degl):
        fmat[1, nocc+i, nocc+i] += 1 / degl
    if mocoef is not None:
        fmat[0] = np.einsum('ui,ij,vj->uv', mocoef, fmat[0], mocoef)
        fmat[1] = np.einsum('ui,ij,vj->uv', mocoef, fmat[1], mocoef)
    return fmat

def condensed_fmat(mol, fmat, dm):
    '''
    Atom-condensed Fukui matrix
    this is according to the Wilberg's definition of bond order
    thus it is therefore computing the 2F_uvP_uv here.
    '''
    aolist = get_aolist(mol)
    cfmat = np.zeros((2, mol.natm, mol.natm))
    for i in range(mol.natm):
        ni = np.where(aolist == i)[0]
        for j in range(mol.natm):
            nj = np.where(aolist == j)[0]
            cfmat[0, i, j] = 2 * np.sum(fmat[0][ni[:,None], nj] * dm[ni[:,None], nj]) 
            cfmat[1, i, j] = 2 * np.sum(fmat[1][ni[:,None], nj] * dm[ni[:,None], nj])
            # cfmat[0, i, j] = np.sum(fmat[0][ni[:,None], nj]**2) expectation value of F_uv
            # cfmat[1, i, j] = np.sum(fmat[1][ni[:,None], nj]**2) expectation value of F_uv
    return cfmat

def cdmft_kernel(mol, mf, mat_cp, mat_ff, aomfull, nocc, nvir, degh, degl):
    dm = mf.make_rdm1()
    ovlp = mol.intor('int1e_ovlp')
    # Fukui matrix in AO basis
    fmat = fukui_matrix(mat_cp, mat_ff, nocc, nvir, degh, degl, mocoef=mf.mo_coeff)
    # Atom-condensed Fukui matrix (Wiberg definition)
    cfmat = condensed_fmat(mol, fmat, dm)
    # Mayer bond order analysis with Fukui matrix
    mayer1 = get_bop(mol, aomfull, dm, ovlp, fmat) # bom_hbt, bop_hbt, bom_fuz, bop_fuz

    #-------- Linear response matrix related analysis --------#

    # # linear response matrix in MO basis
    # lrm = -1 * linres_matrix(mat_cp, nocc, nvir)
    # # linear response matrix in half AO basis [uv,ij]
    # lrm = lrm_AO(lrm, mf.mo_coeff)
    # # Atom-condensed linear response matrix: clrm = condensed_lrm(lrm, mol)
    # # Energy response to the Mayer bond order
    # res3 = enebres_mat(mol, mf, lrm, mayer1[1])
    return cfmat, mayer1 # res3

def append_head_cdmft(filename):
    with open(filename, 'a') as f:
        f.write('CDMFT calculation result\n')
    return 0

def append_cdmft(filename, natm, cfmat, mayer1, res3=None):
    # mayer1: bom_hbt, bop_hbt, bom_fuz, bop_fuz
    # res3: energy response towards the Mayer bond order, 3 components
    # clrm: atom-condensed linear response matrix
    with open(filename, 'a') as f:

        f.write('CDMFT results evaluated analytically...\n')

        f.write('Atom-condensed Fukui Matrix (HOMO, Wiberg)\n')
        for i in range(natm):
            for j in range(natm):
                f.write('%16.10lf  ' % cfmat[0,i,j])
                if (j + 1) == natm:
                    f.write('\n')
        f.write("\n")
        f.write('Atom-condensed Fukui Matrix (LUMO, Wiberg)\n')
        for i in range(natm):
            for j in range(natm):
                f.write('%16.10lf  ' % cfmat[1,i,j])
                if (j + 1) == natm:
                    f.write('\n')
        f.write("\n")
        f.write('Atom-condensed Mayer Bond Order Matrix (BOM, Mulliken)\n')
        for i in range(natm):
            for j in range(natm):
                f.write('%16.10lf  ' % mayer1[0][i,j])
                if (j + 1) == natm:
                    f.write('\n')
        f.write("\n")
        f.write('Atom-condensed Mayer Bond Order Matrix (BOM, Hirshfeld)\n')
        for i in range(natm):
            for j in range(natm):
                f.write('%16.10lf  ' % mayer1[2][i,j])
                if (j + 1) == natm:
                    f.write('\n')
        f.write("\n")
        f.write('Atom-condensed Mayer Bond Order Potential Matrix (BOP-HOMO, Mulliken)\n')
        for i in range(natm):
            for j in range(natm):
                f.write('%16.10lf  ' % mayer1[1][0,i,j])
                if (j + 1) == natm:
                    f.write('\n') 
        f.write("\n")
        f.write('Atom-condensed Mayer Bond Order Potential Matrix (BOP-LUMO, Mulliken)\n')
        for i in range(natm):
            for j in range(natm):
                f.write('%16.10lf  ' % mayer1[1][1,i,j])
                if (j + 1) == natm:
                    f.write('\n') 
        f.write("\n")
        f.write('Atom-condensed Mayer Bond Order Potential Matrix (BOP-HOMO, Hirshfeld)\n')
        for i in range(natm):
            for j in range(natm):
                f.write('%16.10lf  ' % mayer1[3][0,i,j])
                if (j + 1) == natm:
                    f.write('\n') 
        f.write("\n")
        f.write('Atom-condensed Mayer Bond Order Potential Matrix (BOP-LUMO, Hirshfeld)\n')
        for i in range(natm):
            for j in range(natm):
                f.write('%16.10lf  ' % mayer1[3][1,i,j])
                if (j + 1) == natm:
                    f.write('\n') 
        f.write("\n")

        if res3 is not None:
            f.write('!!! HOMO inverse of dB/dN\n')
            for i in range(natm):
                for j in range(natm):
                    f.write('%16.10lf  ' % res3[0][i,j])
                    if (j + 1) == natm:
                        f.write('\n')
            f.write("\n")
            f.write('!!! LUMO inverse of dB/dN\n')
            for i in range(natm):
                for j in range(natm):
                    f.write('%16.10lf  ' % res3[1][i,j])
                    if (j + 1) == natm:
                        f.write('\n')
            f.write("\n")
            f.write('!!! sum of P_ij times inverse of dB/dh_ij\n')
            for i in range(natm):
                for j in range(natm):
                    f.write('%16.10lf  ' % res3[2][i,j])
                    if (j + 1) == natm:
                        f.write('\n')
            f.write("\n")

    return 0
