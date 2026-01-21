import sys
import h5py
import numpy as np
from pyscf import scf,gto,dft
from mokit.lib.gaussian import load_mol_from_fch, mo_fch2py
sys.path.insert(1, '/Users/binwang/Documents/GitHub/PyCDFT/pycdft')
sys.path.insert(1, '/home/binn/Github/PyCDFT/pycdft')
# import acdft
from fileio import read_mo_energy, wfn_info

dfa = ['HYB_GGA_XC_PBEH' , None, 'GGA', 0.25]
filename = 'C2H4_2ex.h5'

fchname = 'C2H4_2ex.fch'
mol = load_mol_from_fch(fchname)
mol.verbose = 3

mf = dft.RKS(mol)
mf.max_cycle = 1
mf.chkfile = filename
mf.grids.atom_grid = (75,434)
mf.kernel()

# occupation
mf.mo_occ[7] = 0
mf.mo_occ[8] = 2
print(mf.mo_occ)
# coefficient
mf.mo_coeff = mo_fch2py(fchname)
print("check coef: ", np.allclose(mo_fch2py(fchname)[0], mo_fch2py(fchname)[1]))
print(mf.mo_coeff)
# orbital energy
mf.mo_energy = read_mo_energy(fchname)
print("check energy: ", np.allclose(read_mo_energy(fchname)[0], read_mo_energy(fchname)[1]))
print(mf.mo_energy)

wfn_info(filename, mf, dfa, part='MBIS')


