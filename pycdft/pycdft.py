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
PyCDFT launcher -- sizes the BLAS thread pools for the machine it lands on,
then runs your job script.

    mpirun -n 8 python pycdft.py runjob.py

instead of

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        mpirun -n 8 python runjob.py


WHY THIS FILE EXISTS
--------------------
Each MPI rank starts its own full set of BLAS threads.  With no thread limit,
N ranks on an N-core node create N*N threads competing for N cores.  Measured
on 4 ranks / 8 cores: 53.4 s vs 21.9 s -- a 2.4x penalty, paid silently.


WHY IT IS A SEPARATE FILE AND NOT A FUNCTION IN acdft.py
--------------------------------------------------------
Every BLAS backend reads its thread variable ONCE, when the shared library is
loaded -- which happens at "import numpy".  A job script imports numpy, h5py
or pyscf before it imports acdft, so by the time any PyCDFT function runs the
thread pools are already sized and the variables are inert.  Library code
therefore cannot fix this; only something that runs BEFORE the first numpy
import can, and that is what this file is.

It imports os, sys and runpy and nothing else -- no numpy, no mpi4py.  All
system interrogation in PyCDFT lives here and nowhere else; the compute
modules stay free of environment and platform code.

(threadpoolctl resizes some pools at runtime and would avoid the extra
argument, but it cannot touch Apple's Accelerate -- exactly the backend
VECLIB_MAXIMUM_THREADS names -- so it is not a general answer.)


HOW THE THREAD COUNT IS CHOSEN
------------------------------
    threads = (cores this process may use) // (ranks sharing this node)

Both quantities are interrogated rather than assumed, because the obvious
answer to each is wrong on a cluster:

  * "cores this process may use" is NOT os.cpu_count().  A batch node reports
    all 128 of its cores even when the scheduler granted the job 8, so
    cpu_count() would over-subscribe by 16x.  The scheduler's own variable is
    asked first, then the kernel affinity mask (which reflects cgroups,
    cpusets and taskset), and only then the raw machine size.

  * "ranks sharing this node" is NOT the global rank count.  Threads compete
    per node, so 4 nodes x 8 ranks on 32-core nodes should get 4 threads per
    rank, not 32 // 32 = 1.

Both are read from the launcher's and scheduler's environment rather than
from mpi4py, so MPI is not initialised behind the job script's back.

Supported: Open MPI (and Spectrum MPI), MPICH/Hydra, Intel MPI, MVAPICH2,
MS-MPI, SLURM, PBS/Torque, LSF, SGE/UGE, and a bare laptop with no launcher
at all.


USAGE
-----
    mpirun -n 8 python pycdft.py runjob.py
    srun   -n 64 python pycdft.py runjob.py            # SLURM, multi-node
    python pycdft.py runjob.py                         # serial run
    python pycdft.py runjob.py arg1 arg2               # args reach the script

    python pycdft.py --threads 4 runjob.py             # override the choice
    python pycdft.py --quiet runjob.py                 # no banner line
    python pycdft.py --dry-run runjob.py               # report and exit
    python pycdft.py --help
'''
import os
import sys
import runpy

# Thread variables, one per BLAS/OpenMP backend PyCDFT can end up linked to.
# All are set: which one is live depends on how numpy, scipy and pyscf were
# built, and setting an unused one is harmless.
THREAD_VARS = (
    'OMP_NUM_THREADS',          # OpenMP runtime: libgomp / libomp / libiomp5
    'OPENBLAS_NUM_THREADS',     # OpenBLAS
    'MKL_NUM_THREADS',          # Intel MKL
    'VECLIB_MAXIMUM_THREADS',   # Apple Accelerate / vecLib
    'BLIS_NUM_THREADS',         # BLIS (AMD AOCL)
    'NUMEXPR_NUM_THREADS',      # numexpr, if pulled in by a dependency
)

# Ranks on THIS node -- the population that actually competes for its cores.
LOCAL_RANK_COUNT_VARS = (
    'OMPI_COMM_WORLD_LOCAL_SIZE',   # Open MPI, IBM Spectrum MPI
    'MPI_LOCALNRANKS',              # MPICH / Hydra
    'PMI_LOCAL_SIZE',               # Intel MPI, MPICH
    'MV2_COMM_WORLD_LOCAL_SIZE',    # MVAPICH2
    'SLURM_STEP_TASKS_PER_NODE',    # SLURM STEP (srun) -- reflects this step,
                                    # unlike SLURM_NTASKS_PER_NODE which keeps
                                    # the batch value inside a step
    'SLURM_NTASKS_PER_NODE',        # SLURM batch; may read "4(x2)"
    'PBS_NUM_PPN',                  # PBS / Torque
)

# Global rank count.  Correct on a single node; on many nodes it over-counts,
# which under-estimates the thread budget -- the harmless direction to err.
GLOBAL_RANK_COUNT_VARS = (
    'OMPI_COMM_WORLD_SIZE',         # Open MPI
    'PMI_SIZE',                     # MPICH, Intel MPI, MS-MPI
    'MV2_COMM_WORLD_SIZE',          # MVAPICH2
    'SLURM_NTASKS', 'SLURM_NPROCS', # SLURM
    'PBS_NP',                       # PBS / Torque
    'NSLOTS',                       # SGE / UGE
)

# Cores the batch system says this TASK owns -- already one rank's share.
SCHEDULER_PER_TASK_CORE_VARS = (
    'SLURM_CPUS_PER_TASK',
)
# Cores the batch system says this NODE owns -- shared by the local ranks.
SCHEDULER_PER_NODE_CORE_VARS = (
    'SLURM_CPUS_ON_NODE',           # SLURM: the node's allocation, cgroup or not
    'LSB_DJOB_NUMPROC',             # LSF
    'PBS_NUM_PPN',                  # PBS / Torque
)

# This rank's index, used only to decide who prints the banner.
RANK_INDEX_VARS = (
    'OMPI_COMM_WORLD_RANK', 'PMI_RANK', 'MV2_COMM_WORLD_RANK',
    'SLURM_PROCID', 'PMIX_RANK',
)


def _leading_int(text):
    '''
    First integer in a string, or None.

    Not a plain int(): SLURM_NTASKS_PER_NODE reads "4(x2)" on heterogeneous
    allocations and would raise, and several launchers pad with whitespace.
    '''
    digits = ''
    for char in text.strip():
        if char.isdigit():
            digits += char
        else:
            break
    return int(digits) if digits else None


def _first_env(names):
    '''(value, variable name) for the first of NAMES that holds a positive
    integer, else (None, None).'''
    for name in names:
        raw = os.environ.get(name)
        if raw:
            value = _leading_int(raw)
            if value and value > 0:
                return value, name
    return None, None


def detect_local_ranks():
    '''(ranks sharing this node, where that came from).'''
    count, source = _first_env(LOCAL_RANK_COUNT_VARS)
    if count:
        return count, source
    count, source = _first_env(GLOBAL_RANK_COUNT_VARS)
    if count:
        return count, source + ' (global)'
    return 1, None


def _physical_cores(allowed):
    '''
    Number of physical cores among the logical CPUs in ALLOWED, via sysfs.

    BLAS gains little from SMT siblings and can lose to them, so a
    hyperthreaded node reporting 128 logical CPUs is really 64 usable ones.
    Linux only; returns None where /sys is absent (macOS, Windows), where the
    caller keeps the logical count.  Pure file reads -- no subprocess.
    '''
    cores = set()
    try:
        for cpu in allowed:
            path = f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list'
            with open(path) as handle:
                siblings = handle.read().strip()
            # the sibling list is identical for every thread of a core, so it
            # doubles as that core's identity
            cores.add(siblings)
    except (OSError, ValueError):
        return None
    return len(cores) or None


def detect_cores():
    '''
    (cores this process may actually use, how it was determined).

    Priority is deliberate: a scheduler's explicit allocation beats the
    kernel's affinity mask, which beats the raw machine size.  Getting this
    wrong on a shared node is the difference between 8 threads and 128.
    '''
    local_ranks, _ = detect_local_ranks()

    # 1. the batch system's per-task answer -- already this rank's own share,
    #    so it must NOT be divided by the rank count later
    per_task, name = _first_env(SCHEDULER_PER_TASK_CORE_VARS)
    if per_task:
        return per_task, name, False

    # 2. the batch system's per-node answer -- shared by the local ranks
    per_node, name = _first_env(SCHEDULER_PER_NODE_CORE_VARS)
    if per_node:
        return per_node, name, True

    # 3. the affinity mask: reflects cgroups, cpusets, taskset, and whatever
    #    binding the MPI launcher applied
    machine = os.cpu_count() or 1
    try:
        allowed = os.sched_getaffinity(0)
    except AttributeError:                       # macOS, Windows
        return machine, 'os.cpu_count', True

    count = len(allowed)
    physical = _physical_cores(allowed)
    label = 'affinity mask'
    if physical and physical < count:
        label = f'affinity mask, {count} logical -> physical'
        count = physical

    # Is this mask this rank's PRIVATE slice, or a set shared by every rank on
    # the node?  Open MPI binds each rank to a core by default, so the mask is
    # private and dividing it again would be wrong (and on 1 core, meaningless).
    # A job-wide cgroup gives every rank the SAME mask, which must be divided.
    # The two are indistinguishable from inside one process, so use the only
    # sound test available: if the masks CANNOT be disjoint -- because
    # len(mask) * ranks would exceed the machine -- they must overlap.
    bound = len(allowed) < (os.cpu_count() or 1)
    private = bound and len(allowed) * local_ranks <= machine
    return count, label + (', private to this rank' if private else ''), not private


def plan_threads(requested=None):
    '''
    (threads per rank, one-line explanation).

    Rounds DOWN throughout: under-use is cheap, over-subscription costs 2.4x.
    --threads overrides when the arithmetic guesses wrong.
    '''
    if requested is not None:
        return requested, 'requested with --threads'

    ranks, rank_source = detect_local_ranks()
    cores, core_source, share = detect_cores()

    if share:
        threads = max(1, cores // ranks)
        why = f'{cores} core(s) ({core_source}) / {ranks} rank(s)'
        why += f' ({rank_source})' if rank_source else \
               ' (no MPI launcher detected -- assuming a serial run)'
    else:
        # already this rank's own allocation -- do not divide again
        threads = max(1, cores)
        why = f'{cores} core(s) ({core_source})'
        if rank_source:
            why += f', {ranks} rank(s) on this node ({rank_source})'
    return threads, why


def apply_threads(threads):
    '''Set every backend variable, returning those that were already set.

    setdefault, never assignment: an explicit setting from the user or the
    batch script always wins, so the old
        OMP_NUM_THREADS=1 mpirun ... python pycdft.py job.py
    form keeps working exactly as before.
    '''
    preset = [name for name in THREAD_VARS if os.environ.get(name)]
    for name in THREAD_VARS:
        os.environ.setdefault(name, str(threads))
    return preset


def is_first_rank():
    '''
    True on rank 0, or when there is no launcher to ask.

    Cannot reuse _first_env: that skips zeros, and zero is precisely the value
    of interest here.
    '''
    for name in RANK_INDEX_VARS:
        raw = os.environ.get(name)
        if raw:
            index = _leading_int(raw)
            if index is not None:
                return index == 0
    return True


def main(argv):
    argv = list(argv)
    requested, quiet, dry_run = None, False, False

    while argv and argv[0].startswith('-'):
        option = argv.pop(0)
        if option in ('-h', '--help'):
            print(__doc__.strip())
            return 0
        elif option == '--quiet':
            quiet = True
        elif option == '--dry-run':
            dry_run = True
        elif option == '--threads':
            if not argv:
                sys.exit('pycdft: --threads needs a value')
            try:
                requested = max(1, int(argv.pop(0)))
            except ValueError as err:
                sys.exit(f'pycdft: --threads: {err}')
        else:
            sys.exit(f'pycdft: unknown option {option!r}  (try --help)')

    if not argv and not dry_run:
        sys.exit(__doc__.strip())

    # Validate before doing anything else, so a typo in the script name fails
    # cleanly instead of after a banner announcing a run that never happens.
    if argv and not os.path.isfile(argv[0]):
        sys.exit(f'pycdft: no such file: {argv[0]}')

    threads, why = plan_threads(requested)
    preset = apply_threads(threads)

    # Every rank runs this code, so ALL reporting is gated to rank 0 -- without
    # this, -n 12 prints twelve interleaved copies of everything.
    speak = (not quiet) and is_first_rank()

    if speak:
        line = f'  [run ] {threads} BLAS thread(s) per rank  <- {why}'
        if preset:
            line += f'\n  [run ] kept from the environment: {", ".join(preset)}'
        ranks, _ = detect_local_ranks()
        machine = os.cpu_count() or 1
        if ranks * threads < machine:
            line += (f'\n  [run ] note: {ranks} rank(s) x {threads} thread(s) '
                     f'= {ranks * threads} of {machine} CPUs on this node')
        print(line, flush=True)

    if dry_run:
        if speak:
            for name in THREAD_VARS:
                print(f'  [run ] {name}={os.environ[name]}')
        return 0

    script, script_args = argv[0], argv[1:]

    # Make the job script behave exactly as "python runjob.py" would:
    # that form puts the script's own directory on sys.path, runpy does not.
    script_dir = os.path.dirname(os.path.abspath(script))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    sys.argv = [script] + script_args

    # Hand over.  numpy is imported by the job script -- that is, after the
    # environment above is in place, which is the entire point of this file.
    runpy.run_path(script, run_name='__main__')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
