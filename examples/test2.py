import sys
import h5py
import numpy as np
from pyscf import scf,gto,dft
from mokit.lib.gaussian import load_mol_from_fch, mo_fch2py
sys.path.insert(1, '/Users/binwang/Documents/GitHub/PyCDFT/pycdft')
sys.path.insert(1, '/home/binn/Github/PyCDFT/pycdft')
# import acdft
from fileio import read_mo_energy
from dataio import wfn_info


dfa = ['HYB_GGA_XC_B3LYP3' , None, 'GGA', 0.2]
filename = 'molecule.h5'

fchname = '../fchk/SO.fchk'
mol = load_mol_from_fch(fchname)
mol.verbose = 3

mf = dft.KS(mol)
mf.max_cycle = 1
mf.chkfile = filename
mf.grids.atom_grid = (75,434)
mf.kernel()

mf.mo_coeff = mo_fch2py(fchname)
mf.mo_energy = read_mo_energy(fchname)

wfn_info(filename, mf, dfa, part='MBIS')


