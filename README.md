# PyCDFT
Python implementation of analytical generalized conceptual density functional theory

## Dependencies
Numpy
Scipy
mpi4py
h5py
PySCF
denspart
*pylibxc
*numba

## Installation
```
conda install -c conda-forge -y numpy scipy h5py mpi4py
conda install -c conda-forge -y pylibxc numba pandas matplotlib jupyter
pip install pyscf
pip install git+https://github.com/theochem/grid.git
pip install git+https://github.com/theochem/denspart.git
```

## Quick start
`mpirun/mpiexec -np 4 python job_script.py`




