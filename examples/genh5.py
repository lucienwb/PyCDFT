#!/usr/bin/env python3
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

'''
PyCDFT step 1 -- build the HDF5 checkpoint from a converged wavefunction.

    python examples/genh5.py

RUN THIS SERIALLY.  Do NOT launch it with mpirun: it writes the checkpoint
with the plain HDF5 driver, and several ranks writing the same file corrupt
it.  Only step 2 (eval_acdft, via runjob.py) is MPI-parallel.

WHAT IT DOES
    Reads converged orbitals from a Gaussian formatted checkpoint (.fch),
    attaches them to a PySCF mean-field object used purely as a container,
    then wfn_info() evaluates the XC kernel, the quadrature grid, the
    atoms-in-molecules weights and the atomic charges, and stores everything
    in the scf/ group of the checkpoint.  The SCF is NOT re-converged here:
    max_cycle=1 only lets PySCF build its structures, and the orbitals it
    produces are immediately replaced by the ones read from the fchk file.
    That is what lets PyCDFT accept a wavefunction from Gaussian, Q-Chem,
    ORCA or anything that can write (or be converted to) fchk format.

    As shipped, this reproduces examples/MBIS/C2H4_gs_ref.dat.  After it runs:
        mpirun -n 8 python pycdft/pycdft.py examples/runjob.py
'''
import pathlib
import numpy as np
from pyscf import dft
from mokit.lib.gaussian import load_mol_from_fch, mo_fch2py

# put the PyCDFT library on the path (see README "Run from anywhere" for the
# permanent, environment-scoped alternative)
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "pycdft"))
from fileio import read_mo_energy, wfn_info

# =========================================================================
# USER SETTINGS
# =========================================================================
fchname = 'C2H4_gs.fch'      # input wavefunction, taken from examples/fch/
h5name  = 'C2H4_gs.h5'       # checkpoint to create -- step 2 reads this

# Reference type.  Set openshell=True for spin-unrestricted references,
# including broken-symmetry / DeltaSCF excited states.  It must match the
# fchk file: a UKS fchk read into RKS silently loses the beta orbitals.
openshell = False

# Density functional approximation:  [exchange, correlation, family, c_HF]
#   family : 'LDA' or 'GGA'   (mGGA is not implemented)
#   c_HF   : fraction of exact exchange, 0.0 for a pure functional
#
# HYBRIDS MUST USE THE *COMBINED* LIBXC NAME so the semilocal kernel is
# scaled correctly.  Giving separate exchange and correlation names together
# with c_HF > 0 double-counts the semilocal exchange -- a silent error.
#
dfa = ['HYB_GGA_XC_PBEH', None, 'GGA', 0.25]           # PBE0   <-- in use
# dfa = ['GGA_X_PBE', 'GGA_C_PBE', 'GGA', 0.0]         # PBE
# dfa = ['HYB_GGA_XC_B3LYP', None, 'GGA', 0.20]        # B3LYP
# dfa = ['LDA_X', 'LDA_C_VWN', 'LDA', 0.0]             # SVWN

# PySCF xc string for the container object.  It only has to reproduce the same
# functional; it does not affect the analytical kernel, which is built from
# `dfa` above by helper.eval_fxc.
xc = 'pbe0'

# Atoms-in-molecules partitioning for the condensed descriptors:
#   'Hirshfeld'  built in, no extra package
#   'MBIS'       needs the optional packages: conda/pip install qc-grid denspart
part = 'MBIS'

# Quadrature grid (radial, angular).  The response integrals live on this
# grid, so it must be finer than a routine energy run; (75, 434) is a sound
# default and (99, 590) a tighter check.
atom_grid = (75, 434)

# =========================================================================
# BUILD THE CHECKPOINT
# =========================================================================
# Resolve paths relative to this script so it runs from any working directory.
here    = pathlib.Path(__file__).resolve().parent
fchpath = str(here / 'fch' / fchname)
h5path  = str(here / h5name)

mol = load_mol_from_fch(fchpath)

mf = dft.UKS(mol) if openshell else dft.RKS(mol)
mf.xc = xc
mf.chkfile = h5path
mf.grids.atom_grid = atom_grid
mf.grids.prune = None        # keep the full grid: pruning removes points the
                             # response quadrature needs
mf.max_cycle = 1             # container only -- orbitals replaced below
mf.kernel()

# Replace the one-cycle orbitals with the converged ones from the fchk file.
mf.mo_coeff  = mo_fch2py(fchpath)
mf.mo_energy = read_mo_energy(fchpath)

# Catch an R/U mismatch here rather than three stages later.
got_open = np.asarray(mf.mo_coeff).ndim == 3
if got_open != openshell:
    raise ValueError(
        f"openshell={openshell} but '{fchname}' contains a "
        f"{'spin-unrestricted' if got_open else 'closed-shell'} wavefunction. "
        f"Set openshell={got_open}."
    )

# Evaluate the XC kernel, AIM weights and charges, and write the scf/ group.
# Optional: pass fxc_level='gga' to wfn_info(...) for the full GGA f_xc kernel (default: 'lda').
# The printed atomic charges are the first thing to check: they should sum to
# the molecular charge and look chemically sensible.
wfn_info(h5path, mf, dfa, part=part)

print(f"\nWrote {h5path}")
print(f"  reference : {'open shell (U)' if openshell else 'closed shell (R)'}")
print(f"  functional: {dfa[0]}{'' if dfa[1] is None else ' + ' + dfa[1]}"
      f"  c_HF = {dfa[3]}")
print(f"  grid      : {atom_grid}, partitioning: {part}")
print(f"\nNext:  mpirun -n 8 python pycdft/pycdft.py examples/runjob.py")
