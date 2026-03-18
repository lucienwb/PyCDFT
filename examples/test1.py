import numpy as np
from pyscf import scf,gto,dft
import os
import sys
sys.path.insert(1, '/Users/binwang/Documents/GitHub/PyCDFT/pycdft')
sys.path.insert(1, '/home/binn/Github/PyCDFT/pycdft')
import acdft
import fileio

dfa = ['HYB_GGA_XC_B3LYP3' , None, 'GGA', 0.2] # GGA_X_B88 GGA_C_LYP
filename = 'Ne.h5'

mol = gto.M(
    atom = '''
        # # HF
        # F   0.00000000    0.00000000    0.09223100
        # H   0.00000000    0.00000000   -0.83008100
        # Li
        Ne   0.00000000    0.00000000    0.00000000
            ''',
    unit = 'Ang',
    basis = 'ccpvtz',
    charge = 0,
    spin = 0,
)
mol.cart = False
mol.symmetry = False
mol.build()

mf = dft.RKS(mol)
mf.xc = 'b3lypg'
mf.damp = 0.6
mf.level_shift = 0.6
mf.diis_space = 12
mf.max_cycle = 200
mf.chkfile = filename
mf.kernel()
fileio.wfn_info(filename, mf, dfa, part='MBIS')


# fileio.fukui_cube_file(filename, window=1, grid_point=(50,50,50), delta=5)
# fileio.lrf_pc_cube_file(filename, atomlist=np.arange(mol.natm), grid_point=(50,50,50), delta=5)

