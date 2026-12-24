# Copyright 2026 The PyCDFT Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import contextlib
import io
import warnings
import numpy as np
from pyscf import scf, gto, dft
from scipy.interpolate import CubicSpline

# NOTE: denspart (GPL-3.0) and qc-grid (LGPL-3.0) are imported LAZILY, inside
# MinBasIterStock(), and NOT at module level.  PyCDFT is Apache-2.0; importing
# a GPL-3.0 module at import time would pull it into every PyCDFT process and
# make the combined work GPL-3.0, which would prevent PyCDFT from being reused
# in permissively licensed codes.  Keeping the import inside the one function
# that needs it makes MBIS a genuinely optional plug-in that the user chooses
# to install, and leaves Hirshfeld (implemented here, no external dependency)
# as the default partitioning scheme.  Do not hoist these imports.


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
    "Sb" : 3, "Te" : 2, "I"  : 1, "Xe" : 0,
    "Cs" : 1, "Ba" : 0, "La" : 1, "Ce" : 2, "Pr" : 3,
    "Nd" : 4, "Pm" : 5, "Sm" : 6, "Eu" : 7, "Gd" : 8,
    "Tb" : 5, "Dy" : 4, "Ho" : 3, "Er" : 2, "Tm" : 1,
    "Yb" : 0, "Lu" : 1, "Hf" : 2, "Ta" : 3, "W"  : 4,
    "Re" : 5, "Os" : 4, "Ir" : 3, "Pt" : 2, "Au" : 1,
    "Hg" : 0, "Tl" : 1, "Pb" : 2, "Bi" : 3, "Po" : 2,
    "At" : 1, "Rn" : 0, "Fr" : 1, "Ra" : 0, "Ac" : 1,
    "Th" : 2, "Pa" : 3, "U"  : 4, "Np" : 5, "Pu" : 6,
    "Am" : 7, "Cm" : 8, "Bk" : 5, "Cf" : 4, "Es" : 3,
    "Fm" : 2, "Md" : 1, "No" : 0, "Lr" : 1,
}


def atom_cspline(atm, atm_coords, radius, uni_rad, atm_dm, atm_weights=None, rho_grid=None):
    '''
    inputs: (1) atom object; (2) atom grid coordinates; (3) grid radius of given atom;
            (4) unique grid radius of given atom; (5) density matrix of given atom;
            (6) optional quadrature weights for exact Lebedev spherical averaging
    return: sphericalized cubic spline function
    '''
    if atm_dm.ndim == 3 and atm_dm.shape[0] == 2:
        atm_dm = atm_dm[0, :, :] + atm_dm[1, :, :]

    if rho_grid is None:
        aoval_sph = dft.numint.eval_ao(atm, atm_coords)
        rho_grid = dft.numint.eval_rho(atm, aoval_sph, atm_dm)

    _, inv_idx = np.unique(radius, return_inverse=True)
    if atm_weights is not None:
        shell_w = np.bincount(inv_idx, weights=atm_weights)
        rhoatm = np.bincount(inv_idx, weights=rho_grid * atm_weights) / shell_w
    else:
        shell_n = np.bincount(inv_idx)
        rhoatm = np.bincount(inv_idx, weights=rho_grid) / shell_n

    # logarithms: ln(rho + 1)
    rhoatm = np.log(rhoatm + 1)
    cspline = CubicSpline(uni_rad, rhoatm, bc_type="natural", extrapolate=True)
    return cspline


def pro_atom(cspline, atm_unc_coord, coords):
    '''
    inputs: (1) cubic spline function; (2) atom coordinate in molecule; (3) molecular grids
    return: pro-atom density on molecular grids for given atom
    '''
    coords_radial = np.sqrt((coords[:, 0] - atm_unc_coord[0])**2
                          + (coords[:, 1] - atm_unc_coord[1])**2
                          + (coords[:, 2] - atm_unc_coord[2])**2)
    out = cspline(coords_radial).flatten()
    # logarithms: e**ln(rho + 1) - 1
    out = np.e**out - 1
    out[out < 0] = 0
    return out


def Hirshfeld(mf, atomspin=atomspin):
    '''
    Atoms in Molecules using standard Hirshfeld method
    '''
    mol = mf.mol
    xc_use = getattr(mf, 'xc', 'HF')

    # Group real atoms by (clean element symbol, resolved basis, resolved ECP) so
    # dictionary basis sets, per-atom basis labels, ECPs, and ghost atoms are respected.
    groups = {}
    for j in range(mol.natm):
        raw_sym = mol.atom_symbol(j)
        if gto.is_ghost_atom(raw_sym) or mol.atom_charge(j) == 0:
            continue
        pure_sym = mol.atom_pure_symbol(j)
        bas_j = mol._basis[raw_sym] if raw_sym in mol._basis else mol._basis.get(pure_sym, mol.basis)
        ecp_j = mol._ecp.get(raw_sym, mol._ecp.get(pure_sym, None)) if getattr(mol, '_ecp', None) else None
        key = (pure_sym, repr(bas_j), repr(ecp_j))
        groups.setdefault(key, (pure_sym, bas_j, ecp_j, []))[3].append(j)

    mol_coords = mol.atom_coords()
    rhoatm = np.zeros((len(mf.grids.weights), mol.natm))
    for pure_sym, bas_j, ecp_j, sph_atom_index in groups.values():
        atm = gto.Mole()
        atm.verbose = 4 if mol.verbose >= 5 else 0
        atm.stdout = mol.stdout
        atm.cart = mol.cart
        atm.atom = [(pure_sym, [0.0, 0.0, 0.0])]
        z_eff = int(mol.atom_charge(sph_atom_index[0]))
        spin_guess = atomspin.get(pure_sym, z_eff % 2)
        if (z_eff - spin_guess) % 2 != 0:
            spin_guess = z_eff % 2
        atm.spin = spin_guess
        atm.basis = {pure_sym: bas_j}
        if ecp_j is not None:
            atm.ecp = {pure_sym: ecp_j}
        atm.charge = 0
        atm.build()

        mf_atm = dft.KS(atm)
        mf_atm.xc = xc_use
        mf_atm.grids.atom_grid = (250, 974)
        mf_atm.grids.prune = None
        mf_atm.level_shift = 0.2
        mf_atm.max_cycle = 200
        mf_atm.kernel()
        if not mf_atm.converged:
            mf_atm = mf_atm.newton()
            mf_atm.max_cycle = 100
            mf_atm.kernel()
        if not mf_atm.converged:
            warnings.warn(
                f"Hirshfeld free-atom KS for {pure_sym!r} (xc={xc_use!r}) did not fully converge.",
                RuntimeWarning,
            )

        atm_dm = mf_atm.make_rdm1()
        if atm_dm.ndim == 3 and atm_dm.shape[0] == 2:
            atm_dm_tot = atm_dm[0, :, :] + atm_dm[1, :, :]
        else:
            atm_dm_tot = atm_dm

        # Filter zero-weight PySCF padding points
        mask = mf_atm.grids.weights != 0
        atm_coords = mf_atm.grids.coords[mask]
        atm_weights = mf_atm.grids.weights[mask]

        radius = np.around(np.linalg.norm(atm_coords, axis=1), decimals=10)
        uni_rad = np.unique(radius)
        aovaltmp = dft.numint.eval_ao(atm, atm_coords)
        rhotmp = dft.numint.eval_rho(atm, aovaltmp, atm_dm_tot)
        cspline = atom_cspline(atm, atm_coords, radius, uni_rad, atm_dm_tot,
                               atm_weights=atm_weights, rho_grid=rhotmp)

        print("Calculated number of electrons for atom {} is".format(pure_sym), np.sum(rhotmp * atm_weights))

        for j in sph_atom_index:
            rhoatm[:, j] = pro_atom(cspline, mol_coords[j], mf.grids.coords)

    rhopro = np.sum(rhoatm, axis=1)
    rhopro[rhopro == 0] = 1e-10
    wgt = (rhoatm.T / rhopro).T
    return wgt


def MinBasIterStock(mf, dm=None):
    '''
    Atoms in Molecules using MBIS method.

    Requires the optional packages denspart (GPL-3.0) and qc-grid (LGPL-3.0),
    which are imported here rather than at module level so that PyCDFT itself
    stays Apache-2.0 and usable without them; see the note at the top of this
    file.  Use part='Hirshfeld' if they are not installed.
    '''
    try:
        from grid.basegrid import Grid
        from denspart.mbis import MBISProModel
        from denspart.vh import optimize_reduce_pro_model
    except ImportError as err:
        raise ImportError(
            "MBIS partitioning needs the optional packages 'denspart' and "
            "'qc-grid':\n"
            "    pip install qc-grid denspart\n"
            "They are licensed GPL-3.0 and LGPL-3.0 respectively and are NOT "
            "required by the rest of PyCDFT (Apache-2.0); part='Hirshfeld' "
            "needs no external package."
        ) from err

    coords = mf.grids.coords
    weights = mf.grids.weights
    atomnums = np.asarray(mf.mol.atom_charges(), dtype=np.int32)
    atomcoords = mf.mol.atom_coords()
    natom = len(atomnums)
    real_idx = np.where(atomnums > 0)[0]
    if len(real_idx) == 0:
        return np.zeros((len(weights), natom), dtype=np.float64)

    if dm is None:
        dm = mf.make_rdm1()
        if dm.ndim == 3 and dm.shape[0] == 2:
            dm = dm[0, :, :] + dm[1, :, :]
    ngrid = coords.shape[0]
    nao = mf.mol.nao_nr()
    blk = max(4096, min(32768, int(128 * 1024 * 1024 // max(1, nao * 8))))
    rho = np.empty(ngrid, dtype=np.float64)
    for p0 in range(0, ngrid, blk):
        p1 = min(p0 + blk, ngrid)
        ao_b = dft.numint.eval_ao(mf.mol, coords[p0:p1], deriv=0)
        rho[p0:p1] = dft.numint.eval_rho(mf.mol, ao_b, dm)

    grid = Grid(coords, weights)
    pro_model_init = MBISProModel.from_geometry(atomnums[real_idx], atomcoords[real_idx])
    if mf.mol.verbose == 0:
        with contextlib.redirect_stdout(io.StringIO()):
            pro_model, _ = optimize_reduce_pro_model(pro_model_init, grid, rho, density_cutoff=1e-20)
    else:
        pro_model, _ = optimize_reduce_pro_model(pro_model_init, grid, rho, density_cutoff=1e-20)

    nreal = len(real_idx)
    pro_atoms = np.empty((len(weights), nreal), dtype=np.float64)
    for k in range(nreal):
        pro_atoms[:, k] = pro_model.compute_proatom(k, grid.points)
    pro_model_dens = np.sum(pro_atoms, axis=1)

    wgt = np.zeros((len(weights), natom), dtype=np.float64)
    nz = pro_model_dens > 0.0
    wgt[np.ix_(nz, real_idx)] = pro_atoms[nz] / pro_model_dens[nz, None]
    return wgt


def get_aimweights(mf, part):
    if part == "Hirshfeld":
        return Hirshfeld(mf)
    elif part == "MBIS":
        return MinBasIterStock(mf)
    elif part == "AVH":
        raise NotImplementedError("AVH not implemented yet!")
    else:
        raise ValueError(f"Unsupported AIM partitioning: {part!r} (expected 'Hirshfeld' or 'MBIS')")


def get_aimcharges(mf, coords, weights, at_wgts):
    dm = mf.make_rdm1()
    if dm.ndim == 3 and dm.shape[0] == 2:
        dm = dm[0, :, :] + dm[1, :, :]
    ngrid = coords.shape[0]
    nao = mf.mol.nao_nr()
    blk = max(4096, min(32768, int(128 * 1024 * 1024 // max(1, nao * 8))))
    rho = np.empty(ngrid, dtype=np.float64)
    for p0 in range(0, ngrid, blk):
        p1 = min(p0 + blk, ngrid)
        ao_b = dft.numint.eval_ao(mf.mol, coords[p0:p1], deriv=0)
        rho[p0:p1] = dft.numint.eval_rho(mf.mol, ao_b, dm)
    return (rho * weights) @ at_wgts
