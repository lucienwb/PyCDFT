from pyscf import scf,gto,dft,ao2mo
from scipy.interpolate import CubicSpline
from numba import njit, prange
import numpy as np
import aim

atomspin = {
    "H"  : 1, "He" : 0, "Li" : 1, "Be" : 0, "B"  : 1,
    "C"  : 2, "N"  : 3, "O"  : 2, "F"  : 1, "Ne" : 0,
    "Na" : 1, "Mg" : 0, "Al" : 1, "Si" : 2, "P"  : 3,
    "S"  : 2, "Cl" : 1, "Ar" : 0, "K"  : 1, "Ca" : 0,
    "Sc" : 1, "Ti" : 2, "V"  : 3, "Cr" : 6, "Mn" : 5,
    "Fe" : 4, "Co" : 3, "Ni" : 2, "Cu" : 1, "Zn" : 0,
    "Ga" : 1, "Ge" : 2, "As" : 3, "Se" : 2, "Br" : 1,
    "Kr" : 0, "Rb" : 1, "Sr" : 0, "Y"  : 1, "Zr" : 2,
    "Nb" : 5, "Mo" : 6, "Tc" : 5, "Ru" : 4, "Rh" : 3,
    "Pd" : 0, "Ag" : 1, "Cd" : 0, "In" : 1, "Sn" : 2,
    "Sb" : 3, "Te" : 2, "I"  : 1, "Xe" : 0
}

@njit
def delta(i, j):
    if i == j:
        return 1
    else:
        return 0

def atom_cspline(atm, atm_coords, radius, uni_rad, atm_dm):
    '''
    inputs: (1) atom object; (2) atom grid coordinates; (3) gird radius of given atom;
            (4) unique grid radius of given atom; (5) density matrix of given atom
    return: sphericalized cubic spline function
    '''
    if atm_dm.shape[0] == 2:
        atm_dm = atm_dm[0,:,:] + atm_dm[1,:,:]

    rhoatm = np.zeros((len(uni_rad)))
    for r in range(len(uni_rad)):
        cyc_idx = np.where(radius == uni_rad[r])[0]
        cyc_coords = atm_coords[cyc_idx]
        aoval_sph_tmp = dft.numint.eval_ao(atm, cyc_coords)
        rho_sph_tmp = dft.numint.eval_rho(atm, aoval_sph_tmp, atm_dm)
        rhoatm[r] = (np.sum(rho_sph_tmp) / len(cyc_idx))
    # logarithms: ln(rho + 1)
    rhoatm = np.log(rhoatm + 1) 
    cspline = CubicSpline(uni_rad, rhoatm, bc_type = "natural", extrapolate = True)
    return cspline

def pro_atom(cspline, atm_unc_coord, coords):
    '''
    inputs: (1) cubic spline function; (2) atom coordinate in molecule; (3) molecular grids
    return: pro-atom density on molecular grids for given atom
    '''
    coords_radial = np.sqrt((coords[:,0] - atm_unc_coord[0])**2
                          + (coords[:,1] - atm_unc_coord[1])**2
                          + (coords[:,2] - atm_unc_coord[2])**2)
    out = cspline(coords_radial).flatten()
    # logarithms: e**ln(rho + 1) - 1
    out = np.e**out - 1 
    out[out < 0] = 0
    return out

def Atomic_weight(mol, myrks, atomspin):
    '''
    Atoms in Molecules using standard Hirshfeld method
    '''
    symbol_list=np.empty((mol.natm), dtype='<U2')
    for i in range(mol.natm):
        # List of full atomic symbols in given molecule
        symbol_list[i] = mol.atom_symbol(i) 
    # List of unique atomic symbols to be sphericalized
    uni_symbol_list = np.unique(symbol_list) 
    rhoatm = np.zeros((len(myrks.grids.weights), mol.natm))
    for i in range(len(uni_symbol_list)):
    # List of atomic index that has the same symbol of given molecule to be sphericalized
        sph_atom_index = np.where(uni_symbol_list[i] == symbol_list)[0]
        atm = gto.M()
        atm.atom = [(uni_symbol_list[i],[0.0,0.0,0.0])]
        atm.spin = atomspin[uni_symbol_list[i]]
        atm.basis = mol.basis
        atm.charge = 0
        atm.build()
        mf = dft.RKS(atm)
        mf.xc = myrks.xc
        mf.grids.atom_grid = (250,974)
        mf.grids.prune = None
        mf.level_shift = 0.2
        mf.max_cycle = 200
        mf.kernel()
        atm_dm = mf.make_rdm1()
        atm_coords = mf.grids.coords
        atm_weights = mf.grids.weights
        pyscfbug = np.where(atm_coords[:,0] == 1e4)[0]
        atm_coords = np.delete(atm_coords, pyscfbug, axis=0)
        atm_weights = np.delete(atm_weights, pyscfbug, axis=0)
        radius = np.sqrt(atm_coords[:,0]**2 + atm_coords[:,1]**2 + atm_coords[:,2]**2)
        radius = np.around(radius, decimals = 10)
        uni_rad = np.unique(radius)
        cspline = atom_cspline(atm, atm_coords, radius, uni_rad, atm_dm)
        for j in sph_atom_index:
            rhoatm[:,j] = pro_atom(cspline, mol._atom[j][1], myrks.grids.coords)
    rhopro = np.sum(rhoatm, axis=1)
    rhopro[rhopro == 0] = 1e-10
    wgt=(rhoatm.T / rhopro).T
    return wgt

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
    MO to AO transformation of lrm
    '''
    ret = np.einsum('ua,vb,abcd->uvcd', mocoef, mocoef, lrm)
    # ret  = np.einsum('kc,td,uvcd->uvkt', mocoef, mocoef, tmp1)
    return ret

def get_fdm(mol, mf):
    nmo = mol.nao_nr()
    dm = mf.make_rdm1()
    mo_coeff = mf.mo_coeff # (AO,MO)
    if dm.ndim == 2:
        nocc = np.count_nonzero(mf.mo_occ == 2)
        fdm = np.zeros((2, nmo, nmo))
        fdm[0] = np.outer(mo_coeff[:, nocc-1], mo_coeff[:, nocc-1]) # HOMO
        fdm[1] = np.outer(mo_coeff[:, nocc], mo_coeff[:, nocc]) # LUMO
    if dm.ndim == 3:
        nocc_a = np.count_nonzero(mf.mo_occ[0] == 1)
        nocc_b = np.count_nonzero(mf.mo_occ[1] == 1)
        fdm = np.zeros((4, nmo, nmo))
        fdm[0] = np.outer(mo_coeff[0][:, nocc_a-1], mo_coeff[0][:, nocc_a-1]) # alpha_HOMO
        fdm[1] = np.outer(mo_coeff[0][:, nocc_a]  , mo_coeff[0][:, nocc_a])   # alpha_LUMO
        fdm[2] = np.outer(mo_coeff[1][:, nocc_b-1], mo_coeff[1][:, nocc_b-1]) # beta_HOMO
        fdm[3] = np.outer(mo_coeff[1][:, nocc_b]  , mo_coeff[1][:, nocc_b])   # beta_LUMO
    return dm, fdm

def get_psfs(mol, mf):
    ovlp = mol.intor('int1e_ovlp')
    dm, fdm = get_fdm(mol, mf)
    nao = mol.nao_nr()
    if dm.ndim == 2:
        ps = np.zeros((nao, nao))
        fs = np.zeros((2, nao, nao))
        ps = np.einsum('ut,tv->uv', dm, ovlp)
        fs[0] = np.einsum('ut,tv->uv', fdm[0], ovlp)
        fs[1] = np.einsum('ut,tv->uv', fdm[1], ovlp)
    if dm.ndim == 3:
        ps = np.zeros((2, nao, nao))
        fs = np.zeros((4, nao, nao))
        ps[0] = np.einsum('ut,tv->uv', dm[0] , ovlp)
        ps[1] = np.einsum('ut,tv->uv', dm[1] , ovlp)
        fs[0] = np.einsum('ut,tv->uv', fdm[0], ovlp) # alpha_HOMO
        fs[1] = np.einsum('ut,tv->uv', fdm[1], ovlp) # alpha_LUMO
        fs[2] = np.einsum('ut,tv->uv', fdm[2], ovlp) # beta_HOMO
        fs[3] = np.einsum('ut,tv->uv', fdm[3], ovlp) # beta_LUMO
    return ps, fs

def get_psxs(mol, mf, lrm):
    nao = mol.nao_nr()
    ovlp = mol.intor('int1e_ovlp')
    dm = mf.make_rdm1()
    if dm.ndim == 2:
        ps = np.einsum('ut,tv->uv', dm, ovlp)
        xs = np.einsum('ikst,kj->ijst', lrm, ovlp)
    if dm.ndim == 3:
        ps = np.zeros((2, nao, nao))
        xs = np.zeros((2, nao, nao, nao, nao))
        ps[0] = np.einsum('ut,tv->uv', dm[0] , ovlp)
        ps[1] = np.einsum('ut,tv->uv', dm[1] , ovlp)
        xs[0] = np.einsum('ikst,kj->ijst', lrm[0], ovlp)
        xs[1] = np.einsum('ikst,kj->ijst', lrm[1], ovlp)
    return ps, xs

def get_aolist(mol):
    aos = np.zeros((mol.nao_nr()))
    for i in range(mol.nao_nr()):
        aos[i] = int(mol.ao_labels()[i].split()[0])
    return aos

@njit(parallel = True)
def getAOM_aofull(natm, nmo, aoval, weights, wgt):
    aom = np.zeros((natm, nmo, nmo))
    for k in prange(natm):
        for i in range(nmo):
            for j in range(nmo):
                aom[k,i,j] = np.sum(aoval[:,i] * aoval[:,j] * weights * wgt[:,k])
    return aom

def get_bop(mol, mf, aom):
    ps, fs = get_psfs(mol, mf)
    aolist = get_aolist(mol)
    # Hilbert space
    bom_hbt = np.zeros((mol.natm, mol.natm))
    if ps.ndim == 2:
        bop_hbt = np.zeros((2, mol.natm, mol.natm))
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
    if ps.ndim == 3:
        bop_hbt = np.zeros((4, mol.natm, mol.natm))
        for i in range(mol.natm):
            ni = np.where(aolist == i)[0]
            for j in range(mol.natm):
                nj = np.where(aolist == j)[0]
                # Mayer bond order
                bom_hbt[i, j]     = np.einsum('uv,vu->', ps[0, ni[:,None], nj], ps[0, nj[:,None], ni])
                bom_hbt[i, j]    += np.einsum('uv,vu->', ps[1, ni[:,None], nj], ps[1, nj[:,None], ni])
                # Mayer bond order potential (HOMO: alpha, beta)
                bop_hbt[0, i, j]  = np.einsum('uv,vu->', fs[0, ni[:,None], nj], ps[0, nj[:,None], ni])
                bop_hbt[0, i, j] += np.einsum('uv,vu->', ps[0, ni[:,None], nj], fs[0, nj[:,None], ni])
                bop_hbt[1, i, j]  = np.einsum('uv,vu->', fs[2, ni[:,None], nj], ps[1, nj[:,None], ni])
                bop_hbt[1, i, j] += np.einsum('uv,vu->', ps[1, ni[:,None], nj], fs[2, nj[:,None], ni])
                # Mayer bond order potential (LUMO: alpha, beta)
                bop_hbt[2, i, j]  = np.einsum('uv,vu->', fs[1, ni[:,None], nj], ps[0, nj[:,None], ni])
                bop_hbt[2, i, j] += np.einsum('uv,vu->', ps[0, ni[:,None], nj], fs[1, nj[:,None], ni])
                bop_hbt[3, i, j]  = np.einsum('uv,vu->', fs[3, ni[:,None], nj], ps[1, nj[:,None], ni])
                bop_hbt[3, i, j] += np.einsum('uv,vu->', ps[1, ni[:,None], nj], fs[3, nj[:,None], ni])
        bom_hbt = 2 * bom_hbt
        bop_hbt = 2 * bop_hbt
    # Fuzzy space
    dm, fmat = get_fdm(mol, mf)
    bom_fuz = np.zeros((mol.natm, mol.natm))
    if ps.ndim == 2:
        bop_fuz = np.zeros((2, mol.natm, mol.natm))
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
    if ps.ndim == 3:
        bop_fuz = np.zeros((4, mol.natm, mol.natm))
        for i in range(mol.natm):
            ps_i_a = np.einsum('ut,tv->uv', dm[0], aom[i])
            ps_i_b = np.einsum('ut,tv->uv', dm[1], aom[i])
            fs_i_a0 = np.einsum('ut,tv->uv', fmat[0], aom[i])
            fs_i_a1 = np.einsum('ut,tv->uv', fmat[1], aom[i])
            fs_i_b0 = np.einsum('ut,tv->uv', fmat[2], aom[i])
            fs_i_b1 = np.einsum('ut,tv->uv', fmat[3], aom[i])
            for j in range(mol.natm):
                ps_j_a = np.einsum('ut,tv->uv', dm[0], aom[j])
                ps_j_b = np.einsum('ut,tv->uv', dm[1], aom[j])
                fs_j_a0 = np.einsum('ut,tv->uv', fmat[0], aom[j])
                fs_j_a1 = np.einsum('ut,tv->uv', fmat[1], aom[j])
                fs_j_b0 = np.einsum('ut,tv->uv', fmat[2], aom[j])
                fs_j_b1 = np.einsum('ut,tv->uv', fmat[3], aom[j])
                # Mayer bond order
                bom_fuz[i, j]     = np.einsum('uv,vu->', ps_i_a, ps_j_a)
                bom_fuz[i, j]    += np.einsum('uv,vu->', ps_i_b, ps_j_b)
                # Mayer bond order potential (HOMO: alpha, beta)
                bop_fuz[0, i, j]  = np.einsum('uv,vu->', fs_i_a0, ps_j_a)
                bop_fuz[0, i, j] += np.einsum('uv,vu->', ps_i_a, fs_j_a0)
                bop_fuz[1, i, j]  = np.einsum('uv,vu->', fs_i_b0, ps_j_b)
                bop_fuz[1, i, j] += np.einsum('uv,vu->', ps_i_b, fs_j_b0)
                # Mayer bond order potential (LUMO: alpha, beta)
                bop_fuz[2, i, j]  = np.einsum('uv,vu->', fs_i_a1, ps_j_a)
                bop_fuz[2, i, j] += np.einsum('uv,vu->', ps_i_a, fs_j_a1)
                bop_fuz[3, i, j]  = np.einsum('uv,vu->', fs_i_b1, ps_j_b)
                bop_fuz[3, i, j] += np.einsum('uv,vu->', ps_i_b, fs_j_b1)
        bom_fuz = 2 * bom_fuz
        bop_fuz = 2 * bop_fuz

    return bom_hbt, bom_fuz, bop_hbt, bop_fuz

def eval_fmobop(mol, mf, filename, part="Hirshfeld"):
    nmo = mol.nao_nr()

    # # remove the error points in pyscf grids
    # errpts = np.where(mf.grids.coords[:,0] == 1e4)[0]
    # mf.grids.coords = np.delete(mf.grids.coords, errpts, axis=0)
    # mf.grids.weights = np.delete(mf.grids.weights, errpts, axis=0)


    if part == "Hirshfeld":
        wgt = aim.Hirshfeld(mf)
    if part == "MBIS":
        wgt = aim.MinBasIterStock(mf)
    if part == "AVH":
        raise NotImplementedError("AVH partitioning requires precomputed atomic weights saved in 'avh_<molecule>.npz' file.")
        data = np.load("avh_"+filename[:-4]+".npz") # e.g. avh_H2O.npz
        wgt = np.array(data["atweights_cation"]).T
        mf.grids.coords = data['points']
        mf.grids.weights = data['weights']

    aoval = dft.numint.eval_ao(mol, mf.grids.coords, deriv=0)
    aom = getAOM_aofull(mol.natm, nmo, aoval, mf.grids.weights, wgt)
    bom_hbt, bom_fuz, bop_hbt, bop_fuz= get_bop(mol, mf, aom)
    

    if mf.make_rdm1().ndim == 2:
        nocc = np.count_nonzero(mf.mo_occ == 2.)
        nvir = np.count_nonzero(mf.mo_occ == 0.)
        # lrmat = linresmat(mol, mf, nocc, nvir)
        write_results(filename+".txt", mol.natm, nocc, nvir, mf.mo_energy,
                      bom_hbt, bom_fuz, bop_hbt, bop_fuz, spin=False)
    if mf.make_rdm1().ndim == 3:
        nocc_a = np.count_nonzero(mf.mo_occ[0] == 1.)
        nvir_a = np.count_nonzero(mf.mo_occ[0] == 0.)
        nocc_b = np.count_nonzero(mf.mo_occ[1] == 1.)
        nvir_b = np.count_nonzero(mf.mo_occ[1] == 0.)
        # lrmat = linresmat(mol, mf, np.array([nocc_a, nocc_b]), np.array([nvir_a, nvir_b]))
        write_results(filename+".txt", mol.natm, np.array([nocc_a, nocc_b]), np.array([nvir_a, nvir_b]), mf.mo_energy,
                       bom_hbt, bom_fuz, bop_hbt, bop_fuz, spin=True)
    return 0


def condense_bondres(mol, ps, xs):
    bondres = np.zeros((mol.natm, mol.natm, mol.nao_nr(), mol.nao_nr()))
    nn = np.arange(mol.nao_nr())
    aolist = get_aolist(mol)
    for i in range(mol.natm):
        ni = np.where(aolist == i)[0]
        for j in range(mol.natm):
            nj = np.where(aolist == j)[0]
            bondres[i, j]  = np.einsum('uvpq,vu->pq', xs[ni[:,None,None,None],nj[None,:,None,None],nn[None,None,:,None],nn[None,None,None,:]], ps[nj[:,None], ni])
            bondres[i, j] += np.einsum('uv,vupq->pq', ps[ni[:,None], nj], xs[nj[:,None,None,None],ni[None,:,None,None],nn[None,None,:,None],nn[None,None,None,:]])
    return bondres

def linresmat(mol, mf, nocc, nvir):
    if mf.make_rdm1().ndim == 2:
        moene = mf.mo_energy
        mocoef = mf.mo_coeff
        # IPA M matrix in MO basis
        lrm = np.zeros((nocc, nvir, nocc, nvir))
        for i in range(nocc):
            for j in range(nvir):
                    lrm[i, j, i, j] = moene[j + nocc] - moene[i]
        # linear response matrix in MO basis
        lrm = -1 * linres_matrix(lrm.reshape((nocc * nvir, nocc * nvir)), nocc, nvir)
        # linear response matrix in half AO basis [uv,ij]
        lrm = lrm_AO(lrm, mocoef)
        ps, xs = get_psxs(mol, mf, lrm)
        lrm = condense_bondres(mol, ps, xs)
        lrm = lrm.transpose(0,2,1,3).reshape(mol.natm * mol.nao_nr(), mol.natm * mol.nao_nr())
        lrm = np.linalg.pinv(lrm)
        lrm = lrm.reshape(mol.natm, mol.nao_nr(), mol.natm, mol.nao_nr()).transpose(0,2,1,3)
        dm_mo = np.diag(mf.mo_occ)
        term = np.einsum('ij,abij->ab', dm_mo, lrm)
    if mf.make_rdm1().ndim == 3:
        moene = mf.mo_energy
        mocoef = mf.mo_coeff
        lrm_a = np.zeros((nocc[0], nvir[0], nocc[0], nvir[0]))
        lrm_b = np.zeros((nocc[1], nvir[1], nocc[1], nvir[1]))
        for i in range(nocc[0]):
            for j in range(nvir[0]):
                lrm_a[i, j, i, j] = moene[0, j + nocc[0]] - moene[0, i]
        for i in range(nocc[1]):
            for j in range(nvir[1]):
                lrm_b[i, j, i, j] = moene[1, j + nocc[1]] - moene[1, i]
        lrm_a = -1 * linres_matrix(lrm_a.reshape((nocc[0] * nvir[0], nocc[0] * nvir[0])), nocc[0], nvir[0])
        lrm_b = -1 * linres_matrix(lrm_b.reshape((nocc[1] * nvir[1], nocc[1] * nvir[1])), nocc[1], nvir[1])
        lrm_a = lrm_AO(lrm_a, mocoef[0])
        lrm_b = lrm_AO(lrm_b, mocoef[1])
        ps0, xs0 = get_psxs(mol, mf, lrm_a)
        









def write_results(filename, natm, nocc, nvir, moene, bom_hbt, bom_fuz, bop_hbt, bop_fuz, spin=False):

    with open(filename, 'w') as f:
        f.write("FMO approximation of given molecular system\n")
        f.write("Bond order matrix, derivative of bond order and the inverse of it\n")
        f.write("\n")
        if spin is False:
            f.write("This is a closed-shell system\n")
            f.write("Number of occupied orbitals: %d\n" % nocc)
            f.write("Number of  virtual orbitals: %d\n" % nvir)
            f.write("              orbital\n")
            f.write("LUMO energy: %.5lf\n" % moene[nocc])
            f.write("HOMO energy: %.5lf\n" % moene[nocc-1])
            f.write("\n")
        if spin is True:
            f.write("This is an open-shell system\n")
            f.write("Number of alpha occupied orbitals: %d\n" % nocc[0])
            f.write("Number of  beta occupied orbitals: %d\n" % nocc[1])
            f.write("Number of alpha  virtual orbitals: %d\n" % nvir[0])
            f.write("Number of  beta  virtual orbitals: %d\n" % nvir[1])
            f.write("              alpha      beta\n")
            f.write("LUMO energy: %.5lf  %.5lf\n" % (moene[0,nocc[0]], moene[1,nocc[1]]))
            f.write("HOMO energy: %.5lf  %.5lf\n" % (moene[0,nocc[0]-1], moene[1,nocc[1]-1]))
            f.write("\n")

        f.write('Mayer Bond Order (BO, Mulliken)\n')
        for i in range(natm):
            for j in range(natm):
                f.write('%.8e  ' % bom_hbt[i,j])
                if (j + 1) == natm:
                    f.write('\n')
        f.write("\n")
        f.write('Mayer Bond Order (BO, Hirshfeld)\n')
        for i in range(natm):
            for j in range(natm):
                f.write('%.8e  ' % bom_fuz[i,j])
                if (j + 1) == natm:
                    f.write('\n')
        f.write("\n")


        if spin is False:
            f.write('Derivative of Mayer Bond Order (BO\' HOMO, Mulliken)\n')
            for i in range(natm):
                for j in range(natm):
                    f.write('%.8e  ' % bop_hbt[0,i,j])
                    if (j + 1) == natm:
                        f.write('\n') 
            f.write("\n")
            f.write('Derivative of Mayer Bond Order (BO\' LUMO, Mulliken)\n')
            for i in range(natm):
                for j in range(natm):
                    f.write('%.8e  ' % bop_hbt[1,i,j])
                    if (j + 1) == natm:
                        f.write('\n') 
            f.write("\n")
            f.write('Derivative of Mayer Bond Order (BO\' HOMO, Hirshfeld)\n')
            for i in range(natm):
                for j in range(natm):
                    f.write('%.8e  ' % bop_fuz[0,i,j])
                    if (j + 1) == natm:
                        f.write('\n') 
            f.write("\n")
            f.write('Derivative of Mayer Bond Order (BO\' LUMO, Hirshfeld)\n')
            for i in range(natm):
                for j in range(natm):
                    f.write('%.8e  ' % bop_fuz[1,i,j])
                    if (j + 1) == natm:
                        f.write('\n') 
            f.write("\n")


        if spin is True:
            f.write('Derivative of Mayer Bond Order (BO\' HOMO alpha, Mulliken)\n')
            for i in range(natm):
                for j in range(natm):
                    f.write('%.8e  ' % bop_hbt[0,i,j])
                    if (j + 1) == natm:
                        f.write('\n') 
            f.write("\n")
            f.write('Derivative of Mayer Bond Order (BO\' HOMO beta, Mulliken)\n')
            for i in range(natm):
                for j in range(natm):
                    f.write('%.8e  ' % bop_hbt[1,i,j])
                    if (j + 1) == natm:
                        f.write('\n') 
            f.write("\n")            
            f.write('Derivative of Mayer Bond Order (BO\' LUMO alpha, Mulliken)\n')
            for i in range(natm):
                for j in range(natm):
                    f.write('%.8e  ' % bop_hbt[2,i,j])
                    if (j + 1) == natm:
                        f.write('\n') 
            f.write("\n")
            f.write('Derivative of Mayer Bond Order (BO\' LUMO beta, Mulliken)\n')
            for i in range(natm):
                for j in range(natm):
                    f.write('%.8e  ' % bop_hbt[3,i,j])
                    if (j + 1) == natm:
                        f.write('\n') 
            f.write("\n")
            f.write('Derivative of Mayer Bond Order (BO\' HOMO alpha, Hirshfeld)\n')
            for i in range(natm):
                for j in range(natm):
                    f.write('%.8e  ' % bop_fuz[0,i,j])
                    if (j + 1) == natm:
                        f.write('\n') 
            f.write("\n")
            f.write('Derivative of Mayer Bond Order (BO\' HOMO beta, Hirshfeld)\n')
            for i in range(natm):
                for j in range(natm):
                    f.write('%.8e  ' % bop_fuz[1,i,j])
                    if (j + 1) == natm:
                        f.write('\n') 
            f.write("\n")
            f.write('Derivative of Mayer Bond Order (BO\' LUMO alpha, Hirshfeld)\n')
            for i in range(natm):
                for j in range(natm):
                    f.write('%.8e  ' % bop_fuz[2,i,j])
                    if (j + 1) == natm:
                        f.write('\n')
            f.write("\n")
            f.write('Derivative of Mayer Bond Order (BO\' LUMO beta, Hirshfeld)\n')
            for i in range(natm):
                for j in range(natm):
                    f.write('%.8e  ' % bop_fuz[3,i,j])
                    if (j + 1) == natm:
                        f.write('\n')
            f.write("\n")






