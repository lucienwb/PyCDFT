from pyscf import gto, scf, lo, dft, lib, grad
from scipy import linalg
from scipy import optimize
from numba import njit, prange
import numpy as np
import multiprocessing as mp
import aim

ni = dft.numint.NumInt()

def E_nuc(mol):
    A_t = mol.atom_coords()
    r_ABt = A_t[:, None, :] - A_t[None, :, :]
    r_AB = np.linalg.norm(r_ABt, axis=-1)
    r_AB += np.diag(np.ones(mol.natm) * np.inf)
    A_charge = mol.atom_charges()[:, None] * mol.atom_charges()
    E_nuc = 0.5 * (A_charge / r_AB).sum()
    return E_nuc

def diis_append(space, diis_list, mat):
    '''
    move the DIIS list elements forward by one step and
    append (overwrite) the new matrix to the DIIS list
    '''
    diis_list = np.roll(diis_list, -1, axis=0)
    diis_list[space-1] = mat
    return diis_list

@njit(parallel=True)
def get_AOS2(atom1, atom2, nmo, aoval, weights, wgt):
    '''
    get S_uv for atom1 and atom2
    '''
    aom = np.zeros((2, nmo, nmo))
    for i in prange(nmo):
        for j in range(nmo):
            aom[0,i,j] = np.sum(aoval[:,i] * aoval[:,j] * weights * wgt[:,atom1])
            aom[1,i,j] = np.sum(aoval[:,i] * aoval[:,j] * weights * wgt[:,atom2])
    return aom

def get_smat(mf, atom1, atom2):
    '''
    get S_uv for atom1 and atom2
    '''
    # wgt = AIM.MinBasIterStock(mf)
    wgt = aim.Hirshfeld(mf)
    nmo = mf.mol.nao
    aoval = dft.numint.eval_ao(mf.mol, mf.grids.coords, deriv=0)
    smat = get_AOS2(atom1, atom2, nmo, aoval, mf.grids.weights, wgt)
    return smat

def get_fmat_fmo(mocoef, nocc):
    '''
    get the HOMO Fukui matrix using FMO approximation
    '''
    fmat = np.outer(mocoef[:, nocc-1], mocoef[:, nocc-1])
    return fmat

def get_dm_cation(mf):
    '''
    get the density matrix for the N-1 system
    then transform it to the same basis as the neutral system
    '''
    mol_cation = mf.mol.copy()
    mol_cation.charge = 1
    mol_cation.spin = 1
    mol_cation.build()
    mf_cation = dft.UKS(mol_cation)
    mf_cation.xc = mf.xc
    mf_cation.grids.atom_grid = mf.grids.atom_grid
    mf_cation.kernel()
    dm_cation = mf_cation.make_rdm1()

    cc_inv = linalg.pinv(mf.mo_coeff) # neutral
    cind_a = np.matmul(cc_inv.T, mf_cation.mo_coeff[0].T)
    cind_b = np.matmul(cc_inv.T, mf_cation.mo_coeff[1].T)

    dm_trans  = np.einsum("ij,jk,kl->il", cind_a, dm_cation[0], cind_a.T)
    dm_trans += np.einsum("ij,jk,kl->il", cind_b, dm_cation[1], cind_b.T)

    return dm_cation[0] + dm_cation[1]

def get_bop(fmat, dm, smat):
    fs_a = np.matmul(fmat, smat[0])
    fs_b = np.matmul(fmat, smat[1])
    ps_a = np.matmul(dm, smat[0])
    ps_b = np.matmul(dm, smat[1])
    bop = np.einsum("uv,vu->", fs_a, ps_b) + np.einsum("uv,vu->", ps_a, fs_b)
    bom = np.einsum("uv,vu->", ps_a, ps_b)
    return bop, bom

def mol_slice(atm_id, mol):
    _, _, p0, p1 = mol.aoslice_by_atom()[atm_id]
    return slice(p0, p1)

def get_fock_dft(dm, hc, eri, alpha, xc_v):
    fock = hc + np.einsum("uvkl,kl -> uv", eri, dm) - 0.5 * alpha * np.einsum("ukvl,kl -> uv", eri, dm) + xc_v
    return fock

def get_fock_add_cdft(OP, smat):
    '''
    OP = (P)dm or (F)fmat
    additional term in CDFT: S^A F S^B + S^B F S^A
                        or : S^A P S^B + S^B P S^A
    '''
    fock_add = np.einsum('jc,cd,di->ji', smat[0], OP, smat[1])
    fock_add += np.einsum('jc,cd,di->ji', smat[1], OP, smat[0])
    return fock_add

def sol_ling_V(func, x0=0, max_iter=30):
    v_sol_converged = False
    count = 0
    while not v_sol_converged:
        if count > max_iter:
            raise ValueError("sol_ling_V: Failed to converge CDFT equation after %d iterations!" % count)
        print("sol_ling_V <<< V_cdft: %.7lf, iter %4d" % (x0, count))
        sol = optimize.root_scalar(func, x0=x0, rtol=1e-12, xtol=1e-12, method='secant')
        x0 = sol.root
        v_sol_converged = sol.converged
        count += 1
    return sol

def get_cdft_analysis(V_cdft, mf, atom1, atom2):
    '''
    same function as optimize_v, but return the moene, mocoef, dm
    '''
    # global constant
    nocc = mf.mol.nelec[0]
    so = slice(0, nocc)
    # global matrices
    dm_cation = get_dm_cation(mf)
    smat = get_smat(mf, atom1, atom2) # for Hirshfeld it is fixed
    ovlp = mf.mol.intor("int1e_ovlp")
    xx = linalg.fractional_matrix_power(ovlp, -0.5)
    # initial variables
    dm = mf.make_rdm1()
    dm_old = np.zeros_like(dm)
    vec = mf.mo_coeff
    count = 0
    # inner SCF optimization loop
    while (not np.allclose(dm, dm_old, atol=1e-8, rtol=1e-8)):
        if count > 2000:
            print("        get_cdft_analysis <<< V_cdft: %.7lf, iter %4d, err: %.7lf" % (V_cdft, count, np.linalg.norm(dm - dm_old)))
            raise ValueError("get_cdft_analysis: inner SCF not converged!")
        # update dm
        dm_old = dm
        # get fock matrix
        fock_dft = mf.get_fock(dm=dm)
        fmat = dm_cation - dm # N-1 - N
        fock_cdft = get_fock_add_cdft(fmat, smat)
        fock = fock_dft + V_cdft * fock_cdft
        # get new density matrix
        fockxx = np.einsum("ab,bc,cd->ad", xx.T, fock, xx)
        val, vecxx = np.linalg.eigh(fockxx)
        vec = np.einsum("ij,jk->ik", xx, vecxx)
        dm = 0.6 * dm_old + 0.4 * 2 * np.einsum("ij,jk->ik",vec[:, so], vec[:, so].T)
        count += 1

    return val, vec, dm


def cdft(mf, atom1, atom2, targ, diis_space=6, V_cdft=0.0):
    '''
    close shell CDFT program
    '''
    # global constant
    alpha = 0.2
    natm = mf.mol.natm
    nmo = nao = mf.mol.nao
    nocc = mf.mol.nelec[0]
    so = slice(0, nocc)

    # global matrices
    dm_cation = get_dm_cation(mf)
    ovlp = mf.mol.intor("int1e_ovlp")
    xx = linalg.fractional_matrix_power(ovlp, -0.5) # xx = np.linalg.inv(np.linalg.cholesky(ovlp).T)
    # hc = mf.mol.intor("int1e_kin") + mf.mol.intor("int1e_nuc")
    # eri = mf.mol.intor("int2e")

    # AIM partition matrix for CDFT (can change w.r.t density matrix)
    smat = get_smat(mf, atom1, atom2) # for Hirshfeld it is fixed

    def optimize_v(V_cdft):
        # initial variables
        dm = mf.make_rdm1()
        dm_old = np.zeros_like(dm)
        vec = mf.mo_coeff
        iter = 0

        # DIIS variables
        diis_fock_list = np.zeros((diis_space, nmo, nmo))
        diis_err_list = np.zeros((diis_space, nmo, nmo))
        diis_b_mat = np.zeros((diis_space+1, diis_space+1))

        # inner SCF optimization loop
        while (not np.allclose(dm, dm_old, atol=1e-8, rtol=1e-8)):
            if iter > 1500:
                print("        optimize_v <<< V_cdft: %.7lf, iter %4d, err: %.7lf" % (V_cdft, iter, np.linalg.norm(dm - dm_old)))
                raise ValueError("optimize_v: inner SCF not converged!")
            # debug info
            if iter % 100 == 0:
                print("        optimize_v <<< V_cdft: %7lf, iter %4d, err: %.7lf" % (V_cdft, iter, np.linalg.norm(dm - dm_old)))

            # update dm
            dm_old = dm
            # get fock matrix
            fock_dft = mf.get_fock(dm=dm)
            # fmat = dm_cation - dm # N-1 - N
            fmat = dm - dm_cation # N - N-1

            if targ['type'] == "BO":
                fock_cdft = get_fock_add_cdft(dm, smat)
            if targ['type'] == "BOP":
                fock_cdft = get_fock_add_cdft(fmat, smat)
            fock = fock_dft + V_cdft * fock_cdft

            # DIIS error; append Fock and error
            diis_err = np.einsum('ij,jk,kl->il', fock, dm, ovlp) - np.einsum('ij,jk,kl->il', ovlp, dm, fock)
            diis_err = np.einsum('ij,jk,kl->il', xx, diis_err, xx)
            diis_fock_list = diis_append(diis_space, diis_fock_list, fock)
            diis_err_list = diis_append(diis_space, diis_err_list, diis_err)
            # dRMS = np.mean(diis_err**2)**0.5 # can be used to check convergence

            if iter > diis_space: # turn on DIIS after 2 iterations
                diis_b_mat[-1, :] = -1
                diis_b_mat[:, -1] = -1
                diis_b_mat[-1, -1] = 0

                for bi in range(diis_space):
                    for bj in range(diis_space):
                        if bi >= bj:
                            diis_b_mat[bi, bj] = np.einsum('ij,ij->', diis_err_list[bi], diis_err_list[bj]) # actually it is a vector dot 
                            diis_b_mat[bj, bi] = diis_b_mat[bi, bj]
                # normalize
                # diis_b_mat[:-1, :-1] /= np.abs(diis_b_mat[:-1, :-1]).max()
                
                # diis residual vector
                diis_res = np.zeros(diis_space + 1)
                diis_res[-1] = -1

                # Solve Pulay equations get DIIS coefficients
                diis_coef = np.linalg.solve(diis_b_mat, diis_res)

                # Construct new Fock matrix (overwrite)
                fock = np.zeros_like(fock)
                for bi in range(diis_space):
                    fock += diis_coef[bi] * diis_fock_list[bi]

            # get new density matrix
            fockxx = np.einsum("ab,bc,cd->ad", xx.T, fock, xx)
            val, vecxx = np.linalg.eigh(fockxx)
            vec = np.einsum("ij,jk->ik", xx, vecxx)
            dm = 2 * np.einsum("ij,jk->ik",vec[:, so], vec[:, so].T)
            # dm = 0.6 * dm_old + 0.4 * 2 * np.einsum("ij,jk->ik",vec[:, so], vec[:, so].T)
            iter += 1

        bop, bom = get_bop(fmat, dm, smat)
        
        print("bom: %.8lf, bop: %.8lf" % (bom, bop))
        if targ['type'] == "BO":
            return bom - targ['value']
        if targ['type'] == "BOP":
            return bop - targ['value']

    # solving CDFT equation with initial guess x0=0 and convergence check
    sol = sol_ling_V(optimize_v, x0=V_cdft, max_iter=30)
    print("CDFT convergence: ", sol.converged)
    print("V_cdft: %.8lf, iteration %d, function calls %d" % (sol.root, sol.iterations, sol.function_calls))
    # after convergence, get the energy and gradient
    moene_c, mocoef_c, dm_c = get_cdft_analysis(sol.root, mf, atom1, atom2)
    E_cdft = mf.energy_tot(dm=dm_c)

    return E_cdft, moene_c, mocoef_c, dm_c, sol.root


def mol_geom_update_e(nuchg, new_coord, atom1, atom2, targ, v_c):
    '''
    update the geometry of the molecule and return the energy
    '''
    # rebuild the molecular geometry unit in Bohr
    atomlist = []
    for i in range(len(nuchg)):
        atomlist.append([nuchg[i], new_coord[i]])
    mol_new = gto.Mole()
    mol_new.atom = atomlist
    mol_new.basis = 'sto-3g'
    mol_new.charge = 0
    mol_new.spin = 0
    mol_new.unit = 'Bohr'
    mol_new.build()
    # DFT calculation for inital guess
    mf_new = dft.RKS(mol_new)
    mf_new.xc = 'b3lypg'
    mf_new.grids.atom_grid = (75,434)
    mf_new.kernel()

    E_cdft, moene_c, mocoef_c, dm_c, v_cdft = cdft(mf_new, atom1, atom2, targ, V_cdft=v_c)

    return E_cdft


def atomic_grad(Atom, coords, nuchg, atom1, atom2, targ, v_c, d=1e-4):
    '''
    compute the cdft energy gradient w.r.t one atomic position
    '''
    atom_grad = np.zeros(3)
    for t in range(3):
        coord_1 = coords.copy()
        coord_1[Atom, t] -= d                          # set coord_m1 as (x - h)
        coord_2 = coords.copy()
        coord_2[Atom, t] += d                          # set coord_p1 as (x + h)
        E_m1 = mol_geom_update_e(nuchg, coord_1, atom1, atom2, targ, v_c)  # get f(x-h)
        E_p1 = mol_geom_update_e(nuchg, coord_2, atom1, atom2, targ, v_c)  # get f(x+h)
        atom_grad = (E_p1 - E_m1) / (2 * d)            # return (f(x+h) - f(x-h)) / (2h)
    return atom_grad


def numerical_grad_omp(mf, atom1, atom2, targ, v_c, d=1e-4):
    '''
    compute the cdft energy gradient w.r.t the nuclei position unit in Bohr
    '''
    natom = mf.mol.natm
    coords = mf.mol.atom_coords() # input geometry in Bohr
    nuchg = mf.mol.atom_charges() # atomic nuclear charges

    grad_cdft = np.empty((natom, 3))

    with mp.Pool() as pool:
        results = pool.starmap_async(atomic_grad, [(A, coords, nuchg, atom1, atom2, targ, v_c, d) for A in range(natom)]).get()

    for A in range(natom):
        grad_cdft[A] = results[A]

    return grad_cdft


def numerical_grad(mf, atom1, atom2, targ, v_c, d=1e-4):
    '''
    compute the cdft energy gradient w.r.t the nuclei position
    '''
    natom = mf.mol.natm
    coords = mf.mol.atom_coords() # input geometry in Bohr
    nuchg = mf.mol.atom_charges() # atomic nuclear charges

    grad_cdft = np.empty((natom, 3))
    for A in range(natom):
        for t in range(3):
            coord_1 = coords.copy()
            coord_1[A, t] -= d                          # set coord_m1 as (x - h)
            coord_2 = coords.copy()
            coord_2[A, t] += d                          # set coord_p1 as (x + h)
            E_m1 = mol_geom_update_e(nuchg, coord_1, atom1, atom2, targ, v_c)  # get f(x-h)
            E_p1 = mol_geom_update_e(nuchg, coord_2, atom1, atom2, targ, v_c)  # get f(x+h)
            grad_cdft[A, t] = (E_p1 - E_m1) / (2 * d)        # return (f(x+h) - f(x-h)) / (2h)
    return grad_cdft


def cdft_opt(mf, atom1, atom2, targ, lr=0.5, threshold=1e-6, max_iter=20):
    energy_list = np.zeros(max_iter)
    coords_list = np.zeros((max_iter, mf.mol.natm, 3))
    E_c = mf.energy_tot()
    coords_c = mf.mol.atom_coords() * lib.param.BOHR # in Angstrom
    # initial guess from DFT calculation
    v_c = 0
    moene_c = mf.mo_energy
    mocoef_c = mf.mo_coeff
    dm_c = mf.make_rdm1()
    for it in range(max_iter):
        print("################## Iteration %d ##################" % it)
        print("Energy: %.8lf" % E_c)
        print("V_cdft: %.8lf" % v_c)
        print("Geometry: (in Angstrom)")
        print(coords_c)
        # print("MO energy:")
        # print(moene_c)
        # print("MO coefficient:")
        # print(mocoef_c)
        # print("Density matrix:")
        # print(dm_c)
        print("##################################################")

        # CDFT calculation
        E_c, moene_c, mocoef_c, dm_c, v_c = cdft(mf, atom1, atom2, targ, V_cdft=v_c)
        energy_list[it] = E_c

        # check convergence
        if it > 2 and np.abs(energy_list[it] - energy_list[it-1]) < threshold:
            break

        # get the gradient
        print(">>>iter: %d, Evaluating the gradient..." % it)
        grad_cdft = numerical_grad(mf, atom1, atom2, targ, v_c)
        print(">>>iter: %d, Gradient completed." % it)

        # update geometry and do a DFT calculation for initial guess
        coords_c = (mf.mol.atom_coords() - lr * grad_cdft) * lib.param.BOHR # in Angstrom
        coords_list[it] = coords_c
        mf.mol.set_geom_(coords_c) # update the geometry unit in Angstrom
        mf.kernel()
    return energy_list, coords_list































#### functions that I do not use at the moment ####
def numerical_sol(func, x0, step=1e-1, d=1e-2, tol=1e-6, max_iter=500):
    count = 0
    x = x0
    while count < max_iter:
        print(f"V_cdft: {x}, iteration {count}")
        ret = func(x)
        if np.abs(ret) < tol:  # Check for convergence
            print(f"Converged after {count} iterations.")
            return x
        # Finite difference approximation of the derivative
        fp = (func(x + d) - func(x - d)) / (2 * d)
        if fp == 0:
            raise ValueError("Derivative is zero, cannot proceed!")
        # Update x based on the sign of the derivative
        x = x - step * np.sign(fp) * ret
        
        if count % 10 == 0:
            print("Iteration %d, x value: %.5e, function value: %.5e" % (count, x, ret))
        
        count += 1
    
    raise ValueError("Optimization not converged after maximum iterations!")


def get_nuc_grad_full(mf):
    alpha = 0.2
    natm = mf.mol.natm
    nmo = nao = mf.mol.nao
    nocc = mf.mol.nelec[0]
    so = slice(0, nocc)
    # to be modified
    moene = mf.mo_energy
    dm = mf.make_rdm1()
    mocoef = mf.mo_coeff
    moocc = mf.mo_occ
    # global matrices
    ipovlp = mf.mol.intor("int1e_ipovlp")
    ipkin = mf.mol.intor("int1e_ipkin")
    ipnuc = mf.mol.intor("int1e_ipnuc")
    iperi = mf.mol.intor("int2e_ip1")

    # aoval = dft.numint.eval_ao(mf.mol, mf.grids.coords, deriv=1)
    # rho = dft.numint.eval_rho(mf.mol, aoval, mf.make_rdm1(), xctype="GGA")
    # _, vxc, _, _ = dft.libxc.eval_xc(mf.xc, rho, spin=0, relativity=0, deriv=1, omega=None, verbose=None) # exc, vxc, fxc, kxc
    # print(vxc.shape)

    # compute the gradient
    S_xa = np.zeros((natm, 3, nao, nao)) # d S / d X_a
    kin_xa = np.zeros((natm, 3, nao, nao)) # d K / d X_a
    nuc_xa = np.zeros((natm, 3, nao, nao)) # d v_nuc / d X_a
    eri_xa = np.zeros((natm, 3, nao, nao, nao, nao)) # d eri / d X_a
    for Aa in range(natm):
        sA = mol_slice(Aa, mol=mf.mol)
        S_xa[Aa, :, sA, :] -= ipovlp[:, sA, :]
        kin_xa[Aa, :, sA, :] -= ipkin[:, sA, :]
        nuc_xa[Aa, :, sA, :] -= ipnuc[:, sA, :]
        eri_xa[Aa, :, sA, :, :, :] -= iperi[:, sA]
        eri_xa[Aa, :, :, sA, :, :] -= iperi[:, sA].transpose(0, 2, 1, 3, 4)
        eri_xa[Aa, :, :, :, sA, :] -= iperi[:, sA].transpose(0, 3, 4, 1, 2)
        eri_xa[Aa, :, :, :, :, sA] -= iperi[:, sA].transpose(0, 3, 4, 2, 1)
    S_xa += S_xa.swapaxes(-1, -2)
    kin_xa += kin_xa.swapaxes(-1, -2)
    nuc_xa += nuc_xa.swapaxes(-1, -2)
    Qmat = np.einsum("a,a,ua,va->uv", moocc[so], moene[so], mocoef[:,so], mocoef[:,so])

    E_1_elec = (np.einsum("Atuv, uv -> At", kin_xa+nuc_xa, dm)
        + 0.5  * np.einsum("Atuvkl, uv, kl -> At", eri_xa, dm, dm)
        - 0.25 * np.einsum("Atukvl, uv, kl -> At", eri_xa, dm, dm)
        -        np.einsum("ij, Atij -> At", Qmat[so, so], S_xa[:, :, so, so])
    )

    nuc_Z = np.einsum("M, N -> MN", mf.mol.atom_charges(), mf.mol.atom_charges())
    nuc_V = lib.direct_sum("Mt - Nt -> MNt", mf.mol.atom_coords(), mf.mol.atom_coords())
    nuc_rinv = 1 / (np.linalg.norm(nuc_V, axis=2) + np.diag([np.inf] * natm))
    E_1_nuc = - np.einsum("AM, AM, AMt -> At", nuc_Z, nuc_rinv**3, nuc_V)

    # it does not match with HF gradients
    # print(mf.nuc_grad_method().kernel())
    # print(SCF.get_nuc_grad(mf))
    
    return E_1_elec + E_1_nuc


#### functions that I do not use at the moment ####

#### CDFT analytical gradient ####
def get_nabla_smat_int(nao, atom1, atom2, aoval, weights, wgt):
    nsmat_at1 = np.zeros((3, nao, nao))
    nsmat_at2 = np.zeros((3, nao, nao))
    for i in range(nao):
        for j in range(nao):
            nsmat_at1[0,i,j] = np.sum(aoval[1,:,i] * aoval[0,:,j] * weights * wgt[:,atom1]) #+ np.sum(aoval[0,:,i] * aoval[1,:,j] * weights * wgt[:,atom1])
            nsmat_at1[1,i,j] = np.sum(aoval[2,:,i] * aoval[0,:,j] * weights * wgt[:,atom1]) #+ np.sum(aoval[0,:,i] * aoval[2,:,j] * weights * wgt[:,atom1])
            nsmat_at1[2,i,j] = np.sum(aoval[3,:,i] * aoval[0,:,j] * weights * wgt[:,atom1]) #+ np.sum(aoval[0,:,i] * aoval[3,:,j] * weights * wgt[:,atom1])
            nsmat_at2[0,i,j] = np.sum(aoval[1,:,i] * aoval[0,:,j] * weights * wgt[:,atom2]) #+ np.sum(aoval[0,:,i] * aoval[1,:,j] * weights * wgt[:,atom2])
            nsmat_at2[1,i,j] = np.sum(aoval[2,:,i] * aoval[0,:,j] * weights * wgt[:,atom2]) #+ np.sum(aoval[0,:,i] * aoval[2,:,j] * weights * wgt[:,atom2])
            nsmat_at2[2,i,j] = np.sum(aoval[3,:,i] * aoval[0,:,j] * weights * wgt[:,atom2]) #+ np.sum(aoval[0,:,i] * aoval[3,:,j] * weights * wgt[:,atom2])
    return nsmat_at1, nsmat_at2

def get_nabla_smat(atom1, atom2, mf, wgt):
    nao = mf.mol.nao
    aoval = dft.numint.eval_ao(mf.mol, mf.grids.coords, deriv=1)
    weights = mf.grids.weights
    nsmat_at1, nsmat_at2 = get_nabla_smat_int(nao, atom1, atom2, aoval, weights, wgt)

    return nsmat_at1, nsmat_at2

def get_nabla_smat_Xa(mf, atom1, atom2):
    natm = mf.mol.natm
    nao = mf.mol.nao
    wgt = aim.MinBasIterStock(mf)
    # get nabla S^A and S^B
    nsmat1, nsmat2 = get_nabla_smat(atom1, atom2, mf, wgt)
    # get d S^A / d X_a and d S^B / d X_a w.r.t nuclei X_a
    Ansmat1 = np.zeros((natm, 3, nao, nao))
    Ansmat2 = np.zeros((natm, 3, nao, nao))
    for Aa in range(natm):
        sA = mol_slice(Aa, mol=mf.mol)
        Ansmat1[Aa, :, sA, :] = nsmat1[:, sA, :]
        Ansmat2[Aa, :, sA, :] = nsmat2[:, sA, :]
    Ansmat1 += Ansmat1.swapaxes(-1, -2)
    Ansmat2 += Ansmat2.swapaxes(-1, -2)
    return Ansmat1, Ansmat2, nsmat1, nsmat2

def get_cdft_nuc_grad(mf, atom1, atom2, fmat, moene, mocoef, moocc):
    grad_dft = grad.rks.Gradients(mf).kernel(mo_energy=moene, mo_coeff=mocoef, mo_occ=moocc)
    # grad_cdft contribution
    Ansmat1, Ansmat2, nsmat1, nsmat2 = get_nabla_smat_Xa(mf, atom1, atom2)
    grad_cdft = np.einsum("Atab,bc,cd -> At", Ansmat1, fmat, nsmat2)


    raise NotImplementedError("CDFT analytical gradient is not implemented yet!")

    return 0
#### CDFT analytical gradient ####