import ctypes
import numpy as np
from pyscf import gto,dft,lib,data
from numba import njit, prange


def get_vdwrad(vdwmod):
    vdwrad = np.copy(data.radii.VDW)
    print("Updating VDW radii with modified values:")
    for i in range(len(vdwmod["atomnumbers"])):
        print("atom number:", vdwmod["atomnumbers"][i], "old:", vdwrad[vdwmod["atomnumbers"][i]], "new:", vdwmod["atomvdw"][i])
        vdwrad[vdwmod["atomnumbers"][i]] = vdwmod["atomvdw"][i]
    return vdwrad

def anlyt_diatom_surf(r_a, r_b, r_ab):
    term1 = r_a * (r_a + ((r_a**2 + r_ab**2 - r_b**2) / (2 * r_ab)))
    term2 = r_b * (r_b + ((r_b**2 + r_ab**2 - r_a**2) / (2 * r_ab)))
    return (term1 + term2) * 2 * np.pi

def anlyt_diatom_volm(r_a, r_b, r_ab):
    sum2 = 4 / 3 * np.pi * (r_a**3 + r_b**3)
    term1 = 8 * r_ab * (r_a**3 + r_b**3)
    term2 = -3 * (r_a**4 + r_b**4)
    term3 = 6 * r_a**2 * r_b**2
    term4 = -6 * r_ab**2 * (r_a**2 + r_b**2) + r_ab**4
    ret = sum2 - (np.pi / (12 * r_ab)) * (term1 + term2 + term3 + term4)
    return ret

def get_center(xyz1, xyz2, r1, h, d):
    vec = xyz2 - xyz1
    rr = np.sqrt(r1**2 - h**2)
    frac = rr / d
    ctr = xyz1 + frac * vec
    return ctr[0], ctr[1], ctr[2]

def cycl3d_grid(npts, u, v, r):
    theta = np.linspace(0, 2 * np.pi, npts)
    xyz = np.zeros((npts, 4))
    for i in range(len(theta)):
        xyz[i, 0] = r * (np.cos(theta[i]) * u[0] + np.sin(theta[i]) * v[0])
        xyz[i, 1] = r * (np.cos(theta[i]) * u[1] + np.sin(theta[i]) * v[1])
        xyz[i, 2] = r * (np.cos(theta[i]) * u[2] + np.sin(theta[i]) * v[2])
        xyz[i, 3] = 2 * np.pi * r / npts
    return xyz

def mol_vdw_surf_grid(mol, angpts, vdwrad=None):
    libdft = lib.load_library('libdft')
    molvdw = []
    if vdwrad is None:
        vdwrad = data.radii.VDW # BRAGG, COVALENT, VDW, UFF, MM3
    # get the angular grid
    anggrid = np.empty((angpts, 4))
    libdft.MakeAngularGrid(anggrid.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(angpts))
    # assign the angular grid to molecular grid
    for i in range(mol.natm):
        molvdw.append(np.zeros((angpts, 4)))
        molvdw[i][:, 0] = mol.atom_coords()[i, 0] + anggrid[:, 0] * vdwrad[mol.atom_charge(i)]
        molvdw[i][:, 1] = mol.atom_coords()[i, 1] + anggrid[:, 1] * vdwrad[mol.atom_charge(i)]
        molvdw[i][:, 2] = mol.atom_coords()[i, 2] + anggrid[:, 2] * vdwrad[mol.atom_charge(i)]
        molvdw[i][:, 3] = anggrid[:, 3] * 4 * np.pi * vdwrad[mol.atom_charge(i)]**2
    # remove the points that are inside the vdw radius of other atoms
    for i in range(mol.natm):
        inner = np.zeros(angpts)
        for j in range(angpts):
            for k in range(mol.natm):
                if k == i:
                    continue
                else:
                    rr = np.linalg.norm(molvdw[i][j, :3] - mol.atom_coords()[k])
                    if rr < vdwrad[mol.atom_charge(k)]:
                        inner[j] = 1
                        break
        molvdw[i] = molvdw[i][inner == 0]
    # do Becke weights (do not use it for vdw surfaces)
    # molvdw = Becke_weights(mol, molvdw)
    return molvdw

def mol_vdw_cycl_grid(mol, npts, vdwrad=None):
    if vdwrad is None:
        vdwrad = data.radii.VDW

    cyc_grid = []
    for i in range(mol.natm):
        for j in range(i + 1, mol.natm):
            r1 = vdwrad[mol.atom_charge(i)]
            r2 = vdwrad[mol.atom_charge(j)]
            dd = np.linalg.norm(mol.atom_coord(i) - mol.atom_coord(j))
            if dd >= r1 + r2: # no intersection
                cyc_grid.append(None)
            else: # intersection
                # radius of cycle
                rh = np.sqrt(2 * dd**2 * (r1**2 + r2**2) - (r1**2 - r2**2)**2 - dd**4) / (2 * dd)
                # center of cycle
                ctr_x, ctr_y, ctr_z = get_center(mol.atom_coord(i), mol.atom_coord(j), r1, rh, dd)
                # normal vector of the plane
                normal_vec = (mol.atom_coord(j) - mol.atom_coord(i)) / np.linalg.norm(mol.atom_coord(j) - mol.atom_coord(i))
                # an arbitrary non-parallel vector of the normal vector
                arbo_nonpara_vec = normal_vec + np.array([r1, r2, dd])
                arbo_nonpara_vec /= np.linalg.norm(arbo_nonpara_vec)
                # check if the arbo_nonpara_vec is parallel to the normal vector
                if np.linalg.norm(np.cross(normal_vec, arbo_nonpara_vec)) < 1e-8:
                    raise ValueError("The arbo_nonpara_vec is parallel to the normal vector!")
                # orthonormal vectors u and v in the plane
                u_vec = np.cross(normal_vec, arbo_nonpara_vec)
                u_vec /= np.linalg.norm(u_vec)
                v_vec = np.cross(normal_vec, u_vec)
                v_vec /= np.linalg.norm(v_vec)
                # generate cycle grid
                grid_tmp = cycl3d_grid(npts, u_vec, v_vec, rh)
                grid_tmp += np.array([ctr_x, ctr_y, ctr_z, 0])
                # remove the points that are inside the vdw radius of other atoms
                inner = np.zeros(npts)
                for k in range(npts):
                    for l in range(mol.natm):
                        if l == i or l == j:
                            continue
                        else:
                            rr = np.linalg.norm(grid_tmp[k, :3] - mol.atom_coord(l))
                            if rr < vdwrad[mol.atom_charge(l)]:
                                inner[k] = 1
                                break
                cyc_grid.append(grid_tmp[inner == 0])
    return cyc_grid

def mol_vdw_volm_grid(mol, radpts, angpts, vdwrad=None, outer=False):

    grid = dft.gen_grid.Grids(mol)
    grid.atom_grid = (radpts, angpts)
    grid.build()
    coords_raw = grid.coords
    weights_raw = grid.weights

    if vdwrad is None:
        vdwrad = data.radii.VDW
    if outer is False:
        op = 1
        inner_list = np.zeros_like(weights_raw)
    if outer is True:
        op = 0
        inner_list = np.ones_like(weights_raw)

    for i in range(len(weights_raw)):
        for j in range(mol.natm):
            rr = np.linalg.norm(coords_raw[i] - mol.atom_coord(j))
            if rr < vdwrad[mol.atom_charge(j)]:
                inner_list[i] = op
                break
    coords = coords_raw[inner_list == 1]
    weights = weights_raw[inner_list == 1]
    return coords, weights

def get_dipole_int(mf, ia=True):
    '''
        \braket{i|\vec{r}|j}
    '''
    nocc = np.count_nonzero(mf.mo_occ == 2.)

    dipint = mf.mol.intor('int1e_r')
    mocoef = mf.mo_coeff

    if isinstance(mocoef, tuple):
        mocoef = mocoef[0] + mocoef[1]

    for i in range(3):
        dipint[i] = np.einsum('ui,uv,vj->ij', mocoef, dipint[i], mocoef)
    
    if ia is True:
        return dipint[:, :nocc, nocc:]
    else:
        return dipint

@njit
def numovlp(nocc, nvir, moval, weights):
    ovlp = np.zeros((nocc, nvir))
    for i in range(nocc):
        for j in range(nvir):
            ovlp[i, j] = np.sum(moval[:, i] * moval[:, j + nocc] * weights)
    return ovlp

def eval_surf_rs(mol, surf_grid, vdwrad):
    '''
        \sum^{atom}_A R^{vdw}_A S^{surf}_A
    '''
    ret = 0.0
    for i in range(mol.natm):
        sa = np.sum(surf_grid[i][:,3])
        ra = vdwrad[mol.atom_charge(i)]
        ret += ra * sa
    return ret

def eval_volm_sia(mol, nocc, nvir, mocoef, volm_grid_xyz, volm_grid_w):
    '''
        S^{\vec{r} \notin C^{volm}}_{ia}
    '''
    if isinstance(mocoef, tuple):
        mocoef = mocoef[0] + mocoef[1]

    aoval_volm = dft.numint.eval_ao(mol, volm_grid_xyz, deriv=0)
    moval_volm = np.einsum('pu,ui->pi', aoval_volm, mocoef)
    ovlp_sia = numovlp(nocc, nvir, moval_volm, volm_grid_w)
    return -ovlp_sia

def eval_volm_rho(mf, volm_grid_xyz, volm_grid_w):
    aoval = dft.numint.eval_ao(mf.mol, volm_grid_xyz, deriv=0)
    dm = mf.make_rdm1()
    rho = dft.numint.eval_rho(mf.mol, aoval, dm, xctype='LDA')
    intgral = np.sum(rho * volm_grid_w)
    return mf.mol.nelectron - intgral

def eval_surf_rsia(mol, nocc, nvir, mocoef, surf_grid, vdwrad):
    '''
        \sum^{atom}_A R^{vdw}_A S^{\vec{r} \in S^{surf}_A}_{ia}
    '''
    if isinstance(mocoef, tuple):
        mocoef = mocoef[0] + mocoef[1]

    surf_rsia = np.zeros((mol.natm, nocc, nvir))
    for i in range(mol.natm):
        aoval_surf = dft.numint.eval_ao(mol, surf_grid[i][:,:3], deriv=0)
        moval_surf = np.einsum('pu,ui->pi', aoval_surf, mocoef)
        surf_rsia[i] = numovlp(nocc, nvir, moval_surf, surf_grid[i][:,3])
        surf_rsia[i] *= vdwrad[mol.atom_charge(i)]
    return np.sum(surf_rsia, axis=0)

def eval_surf_rn(mf, surf_grid, vdwrad):
    '''
        \sum^{atoms}_A R^{surf}_A S^{\vec{r} \in S^{surf}_A}_{\rho}
    '''
    dm = mf.make_rdm1()
    if dm.ndim == 3:
        dm = dm[0] + dm[1]

    surf_rn = 0
    for i in range(mf.mol.natm):
        atom_rad = vdwrad[mf.mol.atom_charge(i)]
        atom_surf_grid = surf_grid[i]
        atom_surf_aoval = dft.numint.eval_ao(mf.mol, atom_surf_grid[:,:3], deriv=0)
        atom_surf_rho = dft.numint.eval_rho(mf.mol, atom_surf_aoval, dm, xctype='LDA')
        surf_rn += atom_rad * np.sum(atom_surf_rho * atom_surf_grid[:,3])
    return surf_rn

def eval_surf_nnnra(mf, surf_grid, vdwrad):
    '''
        \sum^{atoms}_A (R^{surf}_A)^2 [S^{\vec{r} \in S^{surf}_A}_{\nabla \rho \cdot \vec{n}}
        + S^{\vec{r} \in S^{surf}_A}_{\frac{2\rho}{R^{surf}_A}}]
    '''
    surf_nnnra = np.zeros(mf.mol.natm)
    for i in range(mf.mol.natm):
        atom_cent = mf.mol.atom_coords()[i]
        atom_rad = vdwrad[mf.mol.atom_charge(i)]
        atom_surf_grid = surf_grid[i]
        atom_surf_rho = dft.numint.eval_ao(mf.mol, atom_surf_grid[:, :3], deriv=1)
        atom_surf_rho = dft.numint.eval_rho(mf.mol, atom_surf_rho, mf.make_rdm1(), xctype='GGA')

        surf_nnnra[i] = 2 * np.sum(atom_surf_rho[0] * atom_surf_grid[:, 3]) / atom_rad

        for j in range(atom_surf_grid.shape[0]):
            nn = np.linalg.norm(atom_surf_grid[j, :3] - atom_cent)
            surf_nnnra[i] += np.sum(atom_surf_rho[1:, j] * nn) * atom_surf_grid[j,3]

    ret = 0
    for i in range(mf.mol.natm):
        atom_rad = vdwrad[mf.mol.atom_charge(i)]
        ret += atom_rad**2 * surf_nnnra[i]
        
    return ret

def eval_cycl_rrn(mf, cycl_grid, vdwrad):
    '''
        \sum^{atoms}_A \sum^{atoms}_{B \neq A} R^{surf}_A R^{surf}_B S^{\vec{r} \in S^{surf}_A \cap S^{surf}_B}_{\rho}
    '''
    cycl_rrn = 0
    ij = 0
    for i in range(mf.mol.natm):
        atom_rad_i = vdwrad[mf.mol.atom_charge(i)]
        for j in range(i + 1, mf.mol.natm):
            atom_rad_j = vdwrad[mf.mol.atom_charge(j)]
            grid_ab = cycl_grid[ij][:, :3]
            cycl_aoval = dft.numint.eval_ao(mf.mol, grid_ab, deriv=0)
            cycl_rho = dft.numint.eval_rho(mf.mol, cycl_aoval, mf.make_rdm1(), xctype='LDA')
            cycl_rrn += atom_rad_i * atom_rad_j * np.sum(cycl_rho * cycl_grid[ij][:,3])
            ij += 1

    return 2 * cycl_rrn

def eval_sed_dvdf(mf, surf_grid, cycl_grid, f_val, vdwrad):
    '''
        \frac{\partial^2 V_c}{\partial f^2} = \sum^{atoms}_A R^{surf}_A [\frac{1}{f} S^{\vec{r} \in S^{surf}_A}_{2} 
        - \sum^{atoms}_{B \neq A} R^{surf}_B S^{\vec{r} \in S^{surf}_A \cap S^{surf}_B}_{1}]
    '''

    ret1 = (2 / f_val) * eval_surf_rs(mf.mol, surf_grid, vdwrad)

    ret2 = 0
    ij = 0
    for i in range(mf.mol.natm):
        atom_rad_i = vdwrad[mf.mol.atom_charge(i)]
        for j in range(i + 1, mf.mol.natm):
            atom_rad_j = vdwrad[mf.mol.atom_charge(j)]
            ret2 += atom_rad_i * atom_rad_j * np.sum(cycl_grid[ij][:,3])
            ij += 1

    return ret1 - 2 * ret2

def eval_numerator(mf, eta, surf_grid, volm_grid_xyz, volm_grid_w, vdwrad=None, lda=None):
    if vdwrad is None:
        vdwrad = data.radii.VDW

    nocc = np.count_nonzero(mf.mo_occ == 2.)
    nvir = np.count_nonzero(mf.mo_occ == 0.)

    v_c = np.sum(volm_grid_w)
    surf_rs = eval_surf_rs(mf.mol, surf_grid, vdwrad)
    volm_sia = eval_volm_sia(mf.mol, nocc, nvir, mf.mo_coeff, volm_grid_xyz, volm_grid_w)
    surf_rsia = eval_surf_rsia(mf.mol, nocc, nvir, mf.mo_coeff, surf_grid, vdwrad)
    dipint = get_dipole_int(mf, ia=True)

    if lda is None: # IPA
        rint_ia = np.zeros((3, nocc, nvir))
        for i in range(nocc):
            for a in range(nvir):
                rint_ia[:, i, a] = dipint[:, i, a] / (mf.mo_energy[nocc + a] - mf.mo_energy[i])
    
    if lda is not None: # LDA
        mat_cp = np.load(lda)['mat_cp'].reshape((nocc, nvir, nocc, nvir))
        rint_ia = np.einsum('via,iajb->vjb', dipint, mat_cp)

    rint_prod = np.zeros((nocc, nvir))
    for i in range(nocc):
        for a in range(nvir):
            rint_prod[i, a]  = (3 + eta) / (3 * v_c) * (surf_rs**2) * volm_sia[i, a]
            rint_prod[i, a] += surf_rs * surf_rsia[i, a]

    ret = 4 * np.einsum('via,ia->v', rint_ia, rint_prod)
    return ret

def eval_denominator(mf, eta, zz, volm_grid_xyz, volm_grid_w, surf_grid, cycl_grid, vdwrad=None, lda=None):
    if vdwrad is None:
        vdwrad = data.radii.VDW

    nocc = np.count_nonzero(mf.mo_occ == 2.)
    nvir = np.count_nonzero(mf.mo_occ == 0.)

    v_c = np.sum(volm_grid_w)
    n3v3 = (3 + eta) / (3 * v_c)
    n3v3sq = (3 + eta) / (3 * v_c**2)
    surf_rs = eval_surf_rs(mf.mol, surf_grid, vdwrad)
    surf_rsia = eval_surf_rsia(mf.mol, nocc, nvir, mf.mo_coeff, surf_grid, vdwrad)
    surf_rn = eval_surf_rn(mf, surf_grid, vdwrad)
    surf_nnnra = eval_surf_nnnra(mf, surf_grid, vdwrad)
    volm_sia = eval_volm_sia(mf.mol, nocc, nvir, mf.mo_coeff, volm_grid_xyz, volm_grid_w)
    volm_rho = eval_volm_rho(mf, volm_grid_xyz, volm_grid_w)
    cycl_rrn = eval_cycl_rrn(mf, cycl_grid, vdwrad)
    sed_dvdf = eval_sed_dvdf(mf, surf_grid, cycl_grid, 1.3, vdwrad)

    ## term 1:
    #     \sum_{ia} term1-1_{ia} * term1-2_{ia}
    ## term 1-1: 
    #     \frac{Z}{\Delta_{ia}}
    ## term 1-2: 
    #     |\frac{(3 + \eta)}{3V_c} (\sum^{atoms}_A R^{surf}_A S^{surf}_A) S^{\vec{r} \notin C^{volm}}_{ia} - \sum^{atoms}_A R^{surf}_A S^{\vec{r} \in S^{surf}_A}_{ia}|^2
    if lda is None: # IPA
        term1 = np.zeros((nocc, nvir))
        for i in range(nocc):
            for a in range(nvir):
                term1[i, a] = zz / (mf.mo_energy[nocc + a] - mf.mo_energy[i])
        term1 = -4 * np.sum(term1 * (n3v3 * surf_rs * volm_sia + surf_rsia)**2)
    if lda is not None: # LDA
        mat_cp = np.load(lda)['mat_cp'].reshape((nocc, nvir, nocc, nvir))
        term1 = n3v3 * surf_rs * volm_sia + surf_rsia
        term1 = -4 * zz * np.einsum('iajb,ia,jb->', mat_cp, term1, term1)

    ## term 2:
    #     (\frac{(3 + \eta)}{3V_c} (\sum^{atoms}_A R^{surf}_A S^{surf}_A))^2 S^{\vec{r} \notin C^{volm}}_{\rho}
    term2 = (n3v3 * surf_rs)**2 * volm_rho

    ## term 3:
    #     \frac{(3 + \eta)}{3V_c^2} (\sum^{atoms}_A R^{surf}_A S^{surf}_A)^2 S^{\vec{r} \notin C^{volm}}_{\rho}
    term3 = n3v3sq * (surf_rs**2) * volm_rho

    ## term 4:
    #     -\frac{(3 + \eta)}{3V_c} \frac{\partial^2 V_c}{\partial f^2} S^{\vec{r} \notin C^{volm}}_{\rho}
    term4 = -1 * n3v3 * sed_dvdf * volm_rho

    ## term 5:
    #     \frac{2(3 + \eta)}{3V_c} (\sum^{atoms}_A R^{surf}_A S^{surf}_A) (\sum^{atoms}_A R^{surf}_A S^{\vec{r} \in S^{surf}_A}_{\rho})
    term5 = 2 * n3v3 * surf_rs * surf_rn

    ## term 6:
    #     -\sum^{atoms}_A (R^{surf}_A)^2 [S^{\vec{r} \in S^{surf}_A}_{\nabla \rho \cdot \vec{n}} + S^{\vec{r} \in S^{surf}_A}_{\frac{2\rho}{R^{surf}_A}}]
    term6 = -1 * surf_nnnra

    ## term 7:
    #     \sum^{atoms}_A \sum^{atoms}_{B \neq A} R^{surf}_A R^{surf}_B S^{\vec{r} \in S^{surf}_A \cap S^{surf}_B}_{\rho}
    term7 = cycl_rrn

    ## term 8:
    # Jochen's new term on september 15, 2025
    term8 = ((zz / v_c) * (1 + eta / 3) * surf_rs * volm_rho + zz * surf_rn) * sed_dvdf / surf_rs

    # print("  surf_rsia, volm_sia:", np.sum(surf_rsia), np.sum(volm_sia))
    # print("  dvdf, volm_rho, n3v3:", sed_dvdf, volm_rho, n3v3)
    # print("  surf_rs, surf_rn:", surf_rs, surf_rn)
    print("term1:", term1)
    print("term2:", term2)
    print("term3:", term3)
    print("term4:", term4)
    print("term5:", term5)
    print("term6:", term6)
    print("term7:", term7)
    print("term8:", term8)

    ret = term1 #+ term2 + term3 + term4 + term5 + term6 + term7 + term8 
    return ret

# def get_dist_mat(mol_coords):
#     natom = mol_coords.shape[0]
#     dist_mat = np.zeros((natom,natom))
#     for i in range(natom):
#         for j in range(natom):
#             if i == j:
#                 dist_mat[i,j] = 0
#             dist_mat[i,j] = np.linalg.norm(mol_coords[i]-mol_coords[j])
#     return dist_mat

# def Becke_weights(mol, molvdw, k_iter=3):
#     colrad = data.radii.BRAGG
#     # get the distance matrix and initialize w_i array
#     dist_mat = get_dist_mat(mol.atom_coords())
#     w_i = np.zeros((mol.natm))
#     s_nu_ij = np.zeros((mol.natm, mol.natm))
#     for i in range(mol.natm): # loop over atoms
#         for j in range(molvdw[i].shape[0]): # loop over points
#             # get the s_nu_ij matrix
#             for ii in range(mol.natm): # for each point loop over atom1
#                 ri = np.linalg.norm(molvdw[i][j, :3] - mol.atom_coords()[ii])
#                 for jj in range(mol.natm): # for each point loop over atom2
#                     if ii == jj:
#                         s_nu_ij[ii, jj] = 1 # we do not use the diagonal elements
#                     else:
#                         rj = np.linalg.norm(molvdw[i][j, :3] - mol.atom_coords()[jj])
#                         mu_nu_ij = (ri - rj) / dist_mat[ii, jj]
#                         chi_ij = colrad[mol.atom_charge(ii)] / colrad[mol.atom_charge(jj)]
#                         u_ij = (chi_ij - 1) / (chi_ij + 1)
#                         a_ij = u_ij / (u_ij**2 - 1)
#                         if a_ij >  0.5: a_ij = 0.5
#                         if a_ij < -0.5: a_ij = -0.5
#                         mu_nu_ij += a_ij * (1 - mu_nu_ij**2)
#                         for k in range(k_iter):
#                             mu_nu_ij = 1.5 * mu_nu_ij - 0.5 * mu_nu_ij**3
#                         s_nu_ij[ii, jj] = 0.5 * (1 - mu_nu_ij)

#             # initialize the w_i array to 1
#             for ii in range(mol.natm):
#                 w_i[ii] = 1
#             # compute the w_i array
#             for ii in range(mol.natm):
#                 for jj in range(mol.natm):
#                     w_i[ii] *= s_nu_ij[ii, jj]
#                     # w_i[jj] *= s_nu_ij[jj, ii]
#             # compute the sum_w_i
#             sum_w_i = np.sum(w_i)
#             # compute the grid weights (normalized)
#             molvdw[i][j, 3] *= w_i[i] / sum_w_i
#     return molvdw

# if __name__ == '__main__':
#     mol = gto.M(
#     atom = '''
#         # atom
#             # He   0.00000000    0.00000000    0.00000000
#         # diatomic molecule
#             H    0.00000000    0.00000000    0.00000000
#             F    0.00000000    0.00000000    2.00000000
#         # water
#             # O    0.00000000    0.00000000    0.11767600
#             # H    0.00000000    0.76026300   -0.47070300
#             # H    0.00000000   -0.76026300   -0.47070300
#         # water dimer
#             # O   -1.50609400   -0.00001800   -0.12024500
#             # H   -1.89916800    0.00011300    0.75611800
#             # H   -0.55049200    0.00001600    0.03948700
#             # O    1.39316800    0.00001700    0.11908800
#             # H    1.67651600   -0.76390600   -0.39306500
#             # H    1.67654800    0.76378000   -0.39328700
#                 ''',
#         unit = 'Ang',
#         basis = 'sto-3g',
#         charge = 0,
#         spin = 0,
#     )
#     mol.build()
#     mf = dft.RKS(mol)
#     mf.xc = 'b3lypg'
#     mf.grids.atom_grid = (75,434)
#     mf.kernel()

#     leb = np.array([6, 14, 26, 38, 50, 74, 86, 110, 146, 170, 194, 230, 266, 302, 350, 434, 590, 770, 974, 1202, 1454, 1730, 2030, 2354, 2702, 3074, 3470, 3890, 4334, 4802, 5294, 5810])

#     vdwrad = data.radii.VDW

#     r_ab = 2 / 0.52917721092
#     r_a = vdwrad[mol.atom_charge(0)]
#     r_b = vdwrad[mol.atom_charge(1)]
#     surf_area = anlyt_diatom_surf(r_a, r_b, r_ab)
#     print("analytical surface:", surf_area)
#     print("R_a:", r_a)
#     print("R_b:", r_b)
#     print("R_ab:", r_ab)

#     for i in range(len(leb)):
#         molvdw = mol_vdw_surf_grid(mol, leb[i], vdwrad)

#         calc_sur = np.sum(molvdw[0][:,3]) + np.sum(molvdw[1][:,3])

#         err = calc_sur - surf_area
#         print("leb: %4d err: %2.5lf calc: %2.5lf" % (leb[i], err, calc_sur)) 