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

# PyCDFT step 2 -- evaluate the CDFT descriptors and dump them to a .dat file.
#
#     mpirun -n 8 python pycdft/pycdft.py examples/runjob.py
#
# As shipped this reproduces examples/MBIS/C2H4_gs_ref.dat, so you can check
# your build:
#     python examples/compare_dat.py examples/MBIS/C2H4_gs_ref.dat \
#            examples/C2H4_gs.dat 1e-6
#
# Works for closed-shell (R) and open-shell (U) checkpoints; the spin channels
# to print are detected automatically.
import pathlib
import h5py
import numpy as np
from mpi4py import MPI

# put the PyCDFT library on the path, computed from this file's location so
# the script runs from any working directory (see README "Run from anywhere"
# for the permanent, environment-scoped alternative)
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "pycdft"))
from acdft import eval_acdft

h5name  = 'C2H4_gs.h5'     # checkpoint built by genh5.py (in examples/)
datname = 'C2H4_gs.dat'    # descriptor dump written next to it

memlimit = 800             # MB per rank
solver   = 'cg'            # 'auto' | 'direct' | 'cg'

# These two are NOT stored in the checkpoint, so set them to match the
# genh5.py that produced h5name.  They go into the .dat header only as a
# record; they do not affect the calculation.  functional and c_HF below ARE
# read from the checkpoint, so those are always correct.
grid = '(75, 434)'
part = 'MBIS'

w = 2                      # orbital window: HOMO-w ... LUMO+w

# resolve paths relative to this script so genh5.py's output is found
# regardless of the working directory
here    = pathlib.Path(__file__).resolve().parent
h5path  = str(here / h5name)
datpath = str(here / datname)

eval_acdft(h5path, memlimit=memlimit, compress=1, solver=solver)

# post-processing on rank 0 only (this script may run under mpirun)
if MPI.COMM_WORLD.Get_rank() == 0:
    with h5py.File(h5path, 'r') as f, open(datpath, 'w') as out:

        # detect the reference type -> which spin channels exist in cdft/
        openshell = f['scf/wfntyp'][()] == b'U'
        spins     = ('a', 'b') if openshell else ('a',)
        channels  = ('aa', 'ab', 'ba', 'bb') if openshell else ('aa',)

        # ---- provenance header: a record of what this calculation was, so the
        #      .dat can be reproduced/checked later.  functional and c_HF are
        #      read from the checkpoint (always correct); grid and partitioning
        #      come from the variables above (the .h5 does not store them). ---
        def _txt(v):                       # decode an HDF5 string (scalar or array)
            if isinstance(v, bytes):     return v.decode()
            if isinstance(v, np.ndarray):
                return _txt(v.item()) if v.ndim == 0 else ' + '.join(_txt(x) for x in v)
            return str(v)

        xc  = _txt(f['scf/dfa_xc'][()])
        chf = float(f['scf/dfa_xx'][()])

        out.write(f"# wfntyp    : {'U (open shell)' if openshell else 'R (closed shell)'}\n")
        out.write(f"# functional: {xc}  c_HF = {chf}\n")
        out.write(f"# grid      : {grid}, partitioning: {part}\n")
        out.write(f"# solver    : {solver}, memlimit = {memlimit} MB/rank\n\n")

        def dump(name, data):
            out.write(f"# {name}  shape={data.shape}\n")
            np.savetxt(out, np.atleast_2d(data), fmt='%.10e')
            out.write("\n")

        # orbital window HOMO-w ... LUMO+w per spin (for ff and eta)
        nmo  = f['scf/nmo'][()]
        homo = {s: f[f'scf/occ_{s}'][()][-1] for s in spins}
        win  = {s: slice(max(0, homo[s] - w), min(nmo, homo[s] + w + 2))
                for s in spins}               # +2: LUMO = HOMO+1, slice end exclusive

        # condensed LRF (natom x natom, full) and condensed orbital Fukui
        # (natom x nmo, columns restricted to the orbital window)
        for s in spins:
            dump(f'lrf_{s}', f[f'cdft/lrf_{s}'][:])
            dump(f'ff_{s} (cols MO {win[s].start}-{win[s].stop-1})',
                 f[f'cdft/ff_{s}'][:][:, win[s]])

        # orbital hardness: only the HOMO-w ... LUMO+w block per spin channel
        for st in channels:
            row, col = st[0], st[1]
            eta = f[f'cdft/eta_{st}'][:]
            dump(f'eta_{st} (rows MO {win[row].start}-{win[row].stop-1}, '
                 f'cols MO {win[col].start}-{win[col].stop-1})',
                 eta[win[row], win[col]])

    print(f'Wrote {datpath}')
