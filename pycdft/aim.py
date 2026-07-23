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

import numpy as np
from pyscf import scf,gto,dft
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
    "Sb" : 3, "Te" : 2, "I"  : 1, "Xe" : 0
}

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

def Hirshfeld(mf, atomspin=atomspin):
    '''
    Atoms in Molecules using standard Hirshfeld method
    '''
    symbol_list=np.empty((mf.mol.natm), dtype=object)
    for i in range(mf.mol.natm):
        # List of full atomic symbols in given molecule
        symbol_tmp = mf.mol.atom_symbol(i) 
        # Remove the number in atomic symbol (if any)
        symbol_tmp = ''.join([i for i in symbol_tmp if not i.isdigit()])
        symbol_list[i] = symbol_tmp
        
    # List of unique atomic symbols to be sphericalized
    uni_symbol_list = np.unique(symbol_list) 
    rhoatm = np.zeros((len(mf.grids.weights), mf.mol.natm))
    for i in range(len(uni_symbol_list)):
    # List of atomic index that has the same symbol of given molecule to be sphericalized
        sph_atom_index = np.where(uni_symbol_list[i] == symbol_list)[0]
        atm = gto.M()
        atm.atom = [(uni_symbol_list[i],[0.0,0.0,0.0])]
        atm.spin = atomspin[uni_symbol_list[i]]
        if isinstance(mf.mol.basis, dict):
            atm.basis = mf.mol.basis[np.array(list(mf.mol.basis.keys()))[sph_atom_index[0]]]
        else:
            atm.basis = mf.mol.basis
        atm.charge = 0
        atm.build()
        mf_atm = dft.KS(atm)
        mf_atm.xc = mf.xc
        mf_atm.grids.atom_grid = (250,974)
        mf_atm.grids.prune = None
        mf_atm.level_shift = 0.2
        mf_atm.max_cycle = 200
        mf_atm.kernel()
        atm_dm = mf_atm.make_rdm1()
        atm_coords = mf_atm.grids.coords
        atm_weights = mf_atm.grids.weights
        pyscfbug = np.where(atm_coords[:,0] == 1e4)[0]
        atm_coords = np.delete(atm_coords, pyscfbug, axis=0)
        atm_weights = np.delete(atm_weights, pyscfbug, axis=0)
        radius = np.sqrt(atm_coords[:,0]**2 + atm_coords[:,1]**2 + atm_coords[:,2]**2)
        radius = np.around(radius, decimals = 10)
        uni_rad = np.unique(radius)
        cspline = atom_cspline(atm, atm_coords, radius, uni_rad, atm_dm)

        ### Debug the real density ###
        if atm_dm.shape[0]==2:
            atm_dm=atm_dm[0,:,:]+atm_dm[1,:,:]
        aovaltmp=dft.numint.eval_ao(atm,atm_coords)
        rhotmp=dft.numint.eval_rho(atm,aovaltmp,atm_dm)
        print("Calculated number of electrons for atom {} is".format(uni_symbol_list[i]),np.sum(rhotmp*atm_weights))
        ### End of Debug real rho ###

        for j in sph_atom_index:
            rhoatm[:,j] = pro_atom(cspline, mf.mol._atom[j][1], mf.grids.coords)
            
            # ### Debug the fitted density ###
            # print("Cspline fitted #N of atom {} is".format(uni_symbol_list[i]),np.sum(rhoatm[:,j]*myrks.grids.weights))
            # ### End of Debug fitted rho ###

    rhopro = np.sum(rhoatm, axis=1)
    rhopro[rhopro == 0] = 1e-10
    wgt=(rhoatm.T / rhopro).T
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
        from denspart.properties import safe_ratio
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
    atomnums = mf.mol.atom_charges()
    atomcoords = mf.mol.atom_coords()
    if dm is None:
        dm = mf.make_rdm1()
        if dm.shape[0] == 2:
            dm = dm[0,:,:] + dm[1,:,:]
    aoval = dft.numint.eval_ao(mf.mol, coords, deriv=0)
    rho = dft.numint.eval_rho(mf.mol, aoval, dm)

    grid = Grid(coords, weights)
    pro_model_init = MBISProModel.from_geometry(atomnums, atomcoords)
    pro_model, localgrids = optimize_reduce_pro_model(pro_model_init, grid, rho, density_cutoff=1e-20)

    pro_model_dens = pro_model.compute_density(grid, localgrids)
    wgt = np.zeros((len(weights), len(atomnums)))
    for iatom, atcoord in enumerate(pro_model.atcoords):
        pro_atom = pro_model.compute_proatom(iatom, grid.points)
        at_weight = safe_ratio(pro_atom, pro_model_dens)
        wgt[:,iatom] = at_weight
    return wgt

def get_aimweights(mf, part):
    if part == "Hirshfeld":
        wgt = Hirshfeld(mf)
    if part == "MBIS":
        wgt = MinBasIterStock(mf)
    if part == "AVH":
        raise NotImplementedError("AVH not implemented yet!")
        data = np.load("avh_"+filename[:-4]+".npz") # e.g. avh_H2O.npz
        wgt = np.array(data["atweights"]).T
        coords = data['points']
        weights = data['weights']
    
    return wgt

def get_aimcharges(mf, coords, weights, at_wgts):
    natom = mf.mol.natm
    dm = mf.make_rdm1()
    if dm.shape[0] == 2:
        dm = dm[0,:,:] + dm[1,:,:]
    aoval = dft.numint.eval_ao(mf.mol, coords, deriv=0)
    rho = dft.numint.eval_rho(mf.mol, aoval, dm)
    qa = np.zeros(natom)
    for i in range(natom):
        qa[i] = np.sum(rho * at_wgts[:,i] * weights)
    return qa