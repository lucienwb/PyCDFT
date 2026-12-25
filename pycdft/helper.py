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

import os
import sys
import h5py
import numpy as np
from pyscf import dft, gto, lib


class _SerialComm:
    def Get_rank(self):
        return 0

    def Get_size(self):
        return 1

    def Barrier(self):
        return None

    def bcast(self, obj, root=0):
        return obj

    def Bcast(self, buf, root=0):
        return None

    def gather(self, obj, root=0):
        return [obj]

    def allreduce(self, obj, op=None):
        return obj

    def Allreduce(self, sendbuf, recvbuf, op=None):
        recvbuf[...] = sendbuf


class _SerialMPI:
    SUM = "SUM"
    MAX = "MAX"
    MIN = "MIN"
    COMM_WORLD = _SerialComm()


_MPI_ENV_VARS = (
    "OMPI_COMM_WORLD_SIZE",
    "OMPI_COMM_WORLD_RANK",
    "PMI_SIZE",
    "PMI_RANK",
    "PMI_LOCAL_SIZE",
    "PMI_FD",
    "PMIX_RANK",
    "PMIX_NAMESPACE",
    "MV2_COMM_WORLD_SIZE",
    "MV2_COMM_WORLD_RANK",
    "MPI_LOCALNRANKS",
    "MPI_LOCALRANKID",
    "HYDRA_CONTROL_FD",
    "PALS_RANKID",
    "ALPS_APP_PE",
    "MSMPI_RANK",
    "MSMPI_LOCALRANK",
)


def _mpi_launcher_detected():
    mpi_mod = sys.modules.get("mpi4py.MPI")
    if mpi_mod is not None:
        try:
            if mpi_mod.Is_initialized():
                return True
        except Exception:
            pass
    for var in _MPI_ENV_VARS:
        if os.environ.get(var):
            return True
    if os.environ.get("SLURM_STEP_ID"):
        ntasks = os.environ.get("SLURM_NTASKS", "1").strip()
        if ntasks.isdigit() and int(ntasks) > 1:
            return True
    procid = os.environ.get("SLURM_PROCID", "").strip()
    if procid.isdigit() and int(procid) > 0:
        return True
    return False


def get_mpi():
    if _mpi_launcher_detected():
        try:
            from mpi4py import MPI as _MPI
            comm = _MPI.COMM_WORLD
            return _MPI, comm, comm.Get_rank(), comm.Get_size()
        except ImportError:
            pass
    comm = _SerialMPI.COMM_WORLD
    return _SerialMPI, comm, 0, 1


def run_on_rank0(comm, fn, *args, bcast_result=False, **kwargs):
    """
    Execute `fn(*args, **kwargs)` on rank 0 while synchronizing all MPI ranks.
    If rank 0 raises an exception, broadcast and re-raise it on all ranks so
    collective execution never deadlocks at `comm.Barrier()`.
    """
    if comm is None or comm.Get_size() <= 1:
        return fn(*args, **kwargs)
    err = None
    res = None
    if comm.Get_rank() == 0:
        try:
            res = fn(*args, **kwargs)
        except BaseException as exc:
            err = exc
    err = comm.bcast(err, root=0)
    if err is not None:
        raise err
    if bcast_result:
        return comm.bcast(res, root=0)
    comm.Barrier()
    return res


def open_h5(filename, mode="a", comm=None):
    if comm is not None and comm.Get_size() > 1:
        if not getattr(h5py.get_config(), "mpi", False):
            raise RuntimeError(
                "Multi-rank MPI execution requires an MPI-enabled h5py build "
                "(e.g. conda install -c conda-forge 'h5py=*=mpi*'), or run serially."
            )
        return h5py.File(filename, mode, driver="mpio", comm=comm)
    return h5py.File(filename, mode)


def load_mol_mpi(filename, comm=None):
    """
    Load `pyscf.gto.Mole` on rank 0 and broadcast to all MPI ranks so HDF5
    file locking is never contended across ranks or nodes.
    """
    if comm is None or comm.Get_size() <= 1:
        return lib.chkfile.load_mol(filename)
    mol_str = run_on_rank0(comm, lambda: lib.chkfile.load_mol(filename).dumps(), bcast_result=True)
    return gto.loads(mol_str)


def check_wfn_type(mf):
    moocc = mf.mo_occ
    if moocc.ndim == 2:
        return "U"
    elif np.any(moocc == 1):
        return "RO"
    else:
        return "R"


def get_degeneracy(moene, th=1e-4):
    nmo = len(moene)
    degmo = np.zeros(nmo)
    for i in range(nmo):
        dd = 0
        for j in range(i, nmo):
            if abs(moene[i] - moene[j]) < th:
                dd += 1
            else:
                break
        degmo[i] = dd
    for i in range(nmo):
        val = degmo[i]
        if val >= 2:
            count = int(val) - 1
            degmo[i + 1 : i + 1 + count] = 0.0
    return degmo


def eval_fxc(mf, exchange, correlation, dfa_type, spin="unpolarized", fxc_level="lda"):
    return eval_fxc_pyscf(mf, exchange, correlation, dfa_type, spin, fxc_level=fxc_level)


def eval_fxc_pyscf(mf, exchange, correlation, dfa_type, spin="unpolarized", fxc_level="lda"):
    ngrid = len(mf.grids.weights)
    if not isinstance(fxc_level, str) or fxc_level.strip().lower() not in ("lda", "gga"):
        raise ValueError(f"Unsupported fxc_level: {fxc_level!r} (expected 'lda' or 'gga')")
    fxc_lv = fxc_level.strip().lower()

    if str(dfa_type).upper() == "HF":
        return np.zeros((ngrid, 3), dtype=np.float64) if spin == "polarized" else np.zeros(ngrid, dtype=np.float64)

    if dfa_type == "LDA":
        level = 0
    elif dfa_type == "GGA":
        level = 1
    elif dfa_type == "mGGA":
        raise NotImplementedError("mGGA functional is not implemented yet!")
    else:
        raise ValueError(f"Unsupported dfa_type: {dfa_type!r}")

    xc_code = exchange if correlation is None else f"{exchange},{correlation}"
    omega, _, _ = dft.libxc.rsh_coeff(xc_code)
    if omega != 0:
        raise NotImplementedError(
            f"Range-separated functional ({xc_code!r}, omega={omega}) is not supported yet!"
        )

    dm = mf.make_rdm1()
    coords = mf.grids.coords
    weights = mf.grids.weights
    nao = mf.mol.nao_nr()
    blk = max(4096, min(32768, int(128 * 1024 * 1024 // max(1, nao * (4 if level >= 1 else 1) * 8))))

    if fxc_lv == "gga" and dfa_type == "GGA":
        ni = dft.numint.NumInt()
        if spin == "unpolarized":
            out = np.zeros((4, 4, ngrid), dtype=np.float64)
            for p0 in range(0, ngrid, blk):
                p1 = min(p0 + blk, ngrid)
                ao_b = dft.numint.eval_ao(mf.mol, coords[p0:p1], deriv=1)
                rho = dft.numint.eval_rho(mf.mol, ao_b, dm, xctype="GGA")
                f2 = np.array(
                    ni.eval_xc_eff(xc_code, rho, deriv=2, xctype="GGA", spin=0)[2],
                    dtype=np.float64,
                    copy=True,
                )
                np.nan_to_num(f2, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                zmask = weights[p0:p1] == 0.0
                if np.any(zmask):
                    f2[:, :, zmask] = 0.0
                out[:, :, p0:p1] = f2
            return out

        if spin == "polarized":
            out = np.zeros((2, 4, 2, 4, ngrid), dtype=np.float64)
            for p0 in range(0, ngrid, blk):
                p1 = min(p0 + blk, ngrid)
                ao_b = dft.numint.eval_ao(mf.mol, coords[p0:p1], deriv=1)
                rho_a = dft.numint.eval_rho(mf.mol, ao_b, dm[0], xctype="GGA")
                rho_b = dft.numint.eval_rho(mf.mol, ao_b, dm[1], xctype="GGA")
                rho = np.stack([rho_a, rho_b], axis=0)
                f2 = np.array(
                    ni.eval_xc_eff(xc_code, rho, deriv=2, xctype="GGA", spin=1)[2],
                    dtype=np.float64,
                    copy=True,
                )
                np.nan_to_num(f2, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                zmask = weights[p0:p1] == 0.0
                if np.any(zmask):
                    f2[:, :, :, :, zmask] = 0.0
                out[:, :, :, :, p0:p1] = f2
            return out

        raise ValueError(f"Unsupported spin argument: {spin!r}")

    if spin == "unpolarized":
        out = np.empty(ngrid, dtype=np.float64)
        for p0 in range(0, ngrid, blk):
            p1 = min(p0 + blk, ngrid)
            ao_b = dft.numint.eval_ao(mf.mol, coords[p0:p1], deriv=level)
            rho = dft.numint.eval_rho(mf.mol, ao_b, dm, xctype=dfa_type)
            v2 = np.array(dft.libxc.eval_xc(exchange, rho, spin=0, deriv=2)[2][0], copy=True)
            if correlation is not None:
                v2 += dft.libxc.eval_xc(correlation, rho, spin=0, deriv=2)[2][0]
            out[p0:p1] = v2
        return out

    if spin == "polarized":
        out = np.empty((ngrid, 3), dtype=np.float64)
        for p0 in range(0, ngrid, blk):
            p1 = min(p0 + blk, ngrid)
            ao_b = dft.numint.eval_ao(mf.mol, coords[p0:p1], deriv=level)
            rho_a = dft.numint.eval_rho(mf.mol, ao_b, dm[0], xctype=dfa_type)
            rho_b = dft.numint.eval_rho(mf.mol, ao_b, dm[1], xctype=dfa_type)
            rho = np.array([rho_a, rho_b])
            v2 = np.array(dft.libxc.eval_xc(exchange, rho, spin=1, deriv=2)[2][0], copy=True)
            if correlation is not None:
                v2 += dft.libxc.eval_xc(correlation, rho, spin=1, deriv=2)[2][0]
            out[p0:p1] = v2
        return out

    raise ValueError(f"Unsupported spin argument: {spin!r}")
