import numpy as np
from pyscf import scf,gto,dft
from mpi4py import MPI
import os
import sys
sys.path.insert(1, '/Users/binwang/Documents/GitHub/PyCDFT/archive')
sys.path.insert(1, '/Users/binwang/Documents/GitHub/PyCDFT/pycdft')
sys.path.insert(1, '/home/binn/Github/PyCDFT/pycdft')
import acdft
import fileio

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# HYB_GGA_XC_B3LYP3 0.2
# GGA_X_B88 GGA_C_LYP
dfa = ['HYB_GGA_XC_B3LYP3' , None, 'GGA', 0.2]
filename = 'molecule.h5'

if rank ==0:
    os.remove(filename) if os.path.exists(filename) else None

    mol = gto.M(
        atom = '''
            # # H2O
            # O    0.00000000    0.00000000    0.11767600
            # H    0.00000000    0.76026300   -0.47070300
            # H    0.00000000   -0.76026300   -0.47070300
            # HF
            F   0.00000000    0.00000000    0.09223100
            H   0.00000000    0.00000000   -0.83008100
            # # NH3
            # N    0.00000000    0.00000000    0.11542300
            # H    0.00000000    0.93793500   -0.26932000
            # H   -0.81227500   -0.46896700   -0.26932000
            # H    0.81227500   -0.46896700   -0.26932000
            # # CH4
            # C    0.00000000    0.00000000    0.00000000
            # H    0.62833800    0.62833800    0.62833800
            # H   -0.62833800   -0.62833800    0.62833800
            # H   -0.62833800    0.62833800   -0.62833800
            # H    0.62833800   -0.62833800   -0.62833800
            # # C2H2
            # C    0.00000000    0.00000000    0.59801200
            # H    0.00000000    0.00000000    1.65960400
            # C    0.00000000    0.00000000   -0.59801200
            # H    0.00000000    0.00000000   -1.65960400
            # # C2H4
            #  C    0.00000000   -0.66206000    0.00000000
            #  H   -0.92067600   -1.23158300    0.00000000
            #  H    0.92066900   -1.23158900    0.00000000
            #  C    0.00000000    0.66206000    0.00000000
            #  H    0.92067600    1.23158300    0.00000000
            #  H   -0.92066900    1.23158900    0.00000000
            # # C2H6
            #  C    0.00000000    0.00000000    0.76356700
            #  H   -0.50804500    0.87999500    1.16097700
            #  H    1.01612000   -0.00001800    1.16097700
            #  H   -0.50807600   -0.87997700    1.16097700
            #  C    0.00000000    0.00000000   -0.76356700
            #  H    0.50804500    0.87999500   -1.16097700
            #  H    0.50807600   -0.87997700   -1.16097700
            #  H   -1.01612000   -0.00001800   -1.16097700
                ''',
        unit = 'Ang',
        basis = 'def2tzvp',
        charge = 0,
        spin = 0,
    )
    mol.cart = False
    mol.symmetry = False
    mol.build()

    mf = dft.KS(mol)
    mf.xc = 'blyp'
    mf.damp = 0.6
    mf.level_shift = 0.6
    mf.diis_space = 12
    mf.max_cycle = 200
    mf.chkfile = filename
    mf.kernel()
else:
    mf = None
mf = comm.bcast(mf, root=0)
comm.Barrier()

acdft.eval_acdft(mf, dfa, filename, part='MBIS')

# fileio.fukui_cube_file(filename, window=1, grid_point=(50,50,50), delta=5)
# fileio.lrf_pc_cube_file(filename, atomlist=np.arange(mol.natm), grid_point=(50,50,50), delta=5)

