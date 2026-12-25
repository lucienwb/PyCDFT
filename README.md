# PyCDFT

**A Python-scriptable library for the analytical evaluation of conceptual density (matrix) functional theory.**

PyCDFT computes CDFT reactivity descriptors and their orbital and matrix generalizations *analytically*, from a single converged mean-field wavefunction — no finite-difference calculations on ionized species. Descriptors come from matrix-free solutions of the coupled-perturbed SCF equations, MPI-parallel, with all data flowing through one HDF5 checkpoint.

- Orbital hardness η<sub>pq</sub>, Fukui functions f<sub>q</sub>(**r**) and Fukui matrices F<sub>m,pq</sub>, and the linear response χ(**r**, **r**′) — as real-space fields and condensed to atoms
- Real-space descriptors exported as Gaussian cube files (VMD, GaussView, Avogadro)
- Closed-shell, spin-unrestricted, and broken-symmetry ΔSCF references
- Hirshfeld (built-in) and MBIS atoms-in-molecules partitioning
- LDA, GGA and global hybrid functionals via Libxc — supports both the default LDA-level and full GGA exchange–correlation response kernels (`fxc_level='lda'` or `'gga'`)

## Installation

PyCDFT is a set of Python modules — no build step. The dependencies are easiest to get right with **conda**, because the compute step needs an MPI-enabled build of h5py and a single, consistent OpenMP runtime, neither of which pip handles reliably.

### Core

Everything except MBIS partitioning and Gaussian `.fch` import — all descriptors, cube files, and the built-in Hirshfeld partitioning. Start from a fresh environment:

```bash
conda create -n pycdft -c conda-forge python=3.11 nomkl \
    numpy scipy mpi4py pyscf pylibxc "h5py=*=mpi*"
conda activate pycdft

git clone https://github.com/lucienwb/PyCDFT.git

# Add pycdft/ to the environment's Python path (optional)
cd PyCDFT
conda env config vars set PYTHONPATH="$PWD/pycdft"
conda deactivate && conda activate pycdft     # reload to apply
```

Two details in the `conda create` line matter:

- **`nomkl`** forces NumPy/SciPy onto OpenBLAS so the whole stack shares one OpenMP runtime.
- **`"h5py=*=mpi*"`** is the parallel-HDF5 build the compute step needs.

### Full functionality

Adds MOKIT (reads Gaussian `.fch` wavefunctions) and denspart + qc-grid (MBIS partitioning):

```bash
# MOKIT
conda install -c mokit -c conda-forge mokit

# MBIS partitioning
pip install git+https://github.com/theochem/grid.git
pip install git+https://github.com/theochem/denspart.git
```

Install MOKIT from the `mokit` conda channel so it uses the same OpenMP runtime as the rest of the environment.

MOKIT (GPL-3.0), denspart (GPL-3.0) and qc-grid (LGPL-3.0) are optional and copyleft. PyCDFT imports them only when you read a `.fch` file or request `part='MBIS'`; the default Hirshfeld partitioning needs none of them, and PyCDFT itself stays Apache-2.0. See `NOTICE`.

## Usage

A calculation runs in two steps sharing one HDF5 checkpoint.

**Step 1 — prepare the checkpoint** (serial): import the wavefunction, set the functional, AIM scheme and grid.

```python
# examples/genh5.py            run:  python examples/genh5.py
from pyscf import dft
from mokit.lib.gaussian import load_mol_from_fch, mo_fch2py
from fileio import read_mo_energy, wfn_info

h5name, fchname = 'C2H4_gs.h5', 'C2H4_gs.fch'
dfa = ['HYB_GGA_XC_PBEH', None, 'GGA', 0.25]   # PBE0: [exchange, correlation, family, c_HF]

mol = load_mol_from_fch(fchname)
mf = dft.RKS(mol)
mf.max_cycle = 1                    # container only: orbitals replaced below
mf.chkfile = h5name
mf.grids.atom_grid = (75, 434)
mf.kernel()

mf.mo_coeff  = mo_fch2py(fchname)   # converged orbitals from the fchk file
mf.mo_energy = read_mo_energy(fchname)

wfn_info(h5name, mf, dfa, part='MBIS')
```

The bundled `examples/genh5.py` runs this against `examples/fch/C2H4_gs.fch` and reproduces `examples/MBIS/C2H4_gs_ref.dat`.

**Step 2 — evaluate the descriptors** (parallel):

```python
# examples/runjob.py
from acdft import eval_acdft

eval_acdft('C2H4_gs.h5', memlimit=800)   # MB per MPI rank
```

Launch it through `pycdft.py`:

```bash
mpirun -n 8 python pycdft/pycdft.py examples/runjob.py     # workstation
srun   -n 64 python pycdft/pycdft.py examples/runjob.py    # SLURM
python pycdft/pycdft.py examples/runjob.py                 # serial
```

Run these from the repository root — the example scripts add the library to
`sys.path` themselves, so no `PYTHONPATH` is needed. To run from any other
directory, set the environment-scoped `PYTHONPATH` from the [Core install](#core).

> **Always use the launcher.** Each MPI rank otherwise starts a full set of BLAS threads, so *N* ranks on an *N*-core node create *N*² threads competing for *N* cores — **2.4× slower**, silently. `pycdft.py` sets the OpenMP/OpenBLAS/MKL/Accelerate/BLIS thread counts to match your allocation, then runs your script unchanged. It must be a launcher, not library code: BLAS reads those variables at `import numpy`, before any PyCDFT function runs. Setting them by hand instead also works and is never overridden.

Read the results:

```python
import h5py
with h5py.File('C2H4_gs.h5', 'r') as f:
    lrf   = f['cdft/lrf_a'][...]     # condensed linear response chi_AB
    fukui = f['cdft/ff_a'][...]      # condensed orbital Fukui f_{A,p}
    eta   = f['cdft/eta_aa'][...]    # orbital hardness eta_pq
```

> **Hybrid functionals** must use the *combined* Libxc name so the semilocal kernel is scaled correctly — PBE0 as `['HYB_GGA_XC_PBEH', None, 'GGA', 0.25]`. Separate exchange and correlation names with `c_HF > 0` double-counts semilocal exchange.

### Cube files

Post-processing only — no recomputation of the response matrices:

```python
import numpy as np, fileio

fileio.fukui_cube_file('C2H4_gs.h5', window=1, grid_point=(50, 50, 50), delta=5)
fileio.lrf_pc_cube_file('C2H4_gs.h5', np.array([0, 1]), grid_point=(50, 50, 50), delta=5)
fileio.lrf_fp_cube_file('C2H4_gs.h5', np.array([0.0, 0.0, 0.0]))
```

## Performance notes

| Setting | Recommendation |
|---|---|
| `solver` | `'auto'` (default) — uses the exact direct factorization whenever the CP matrix fits in `memlimit`, which is both exact and faster; the iterative solver is a memory fallback |
| Layout | Balance ranks × threads, e.g. 36 cores as 6 ranks × 6 threads. Never pure MPI (1 thread/rank) — the AO→MO transformation runs on rank 0 and needs threads |
| `memlimit` | MB per rank. Larger is *not* automatically faster: the optimum is a U-curve set by memory bandwidth |

Check a run against the bundled reference data with `examples/compare_dat.py`. The two-step example above reproduces `examples/MBIS/C2H4_gs_ref.dat`:

```bash
python examples/compare_dat.py examples/MBIS/C2H4_gs_ref.dat examples/C2H4_gs.dat 1e-6
```

## Repository layout

```
pycdft/     library modules (acdft, aim, dataio, fileio, helper, pycdft.py)
examples/   genh5.py, runjob.py, compare_dat.py
            fch/         input wavefunctions (Gaussian .fch)
            Hirshfeld/   reference descriptors, Hirshfeld partitioning
            MBIS/        reference descriptors, MBIS partitioning
```

## Modules

| Module | Responsibility |
|---|---|
| `fileio.py` | wavefunction import, checkpoint preparation (`wfn_info`), cube export, storage utilities |
| `acdft.py` | CDFT engine: integral transformation, CP-matrix assembly, solvers, descriptor contraction (`eval_acdft`) |
| `dataio.py` | dataset creation, chunk layout, compression |
| `aim.py` | Hirshfeld and MBIS weights and charges |
| `helper.py` | wavefunction classification, orbital degeneracy, XC kernels |
| `pycdft.py` | launcher; the only module that inspects the environment |

## Citing

> B. Wang, P. Geerlings, and F. De Proft, *PyCDFT: A Python-scriptable library for analytical evaluation of conceptual density matrix functional theory*, *in preparation*.

## License

[Apache License 2.0](LICENSE). Third-party dependencies keep their own licenses — see `NOTICE`.
