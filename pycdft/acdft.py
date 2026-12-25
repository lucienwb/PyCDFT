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

import h5py
import time
import numpy as np
from pyscf import scf, gto, dft, lib
from pyscf import ao2mo as pyscf_ao2mo   # aliased: this module defines its own ao2mo()
from scipy.sparse.linalg import LinearOperator, cg, gmres, minres
from scipy.linalg import cho_factor, cho_solve, lu_factor, lu_solve, LinAlgError
# from scipy.linalg import pinv
# from numba import njit, prange
import helper
import dataio

MPI, comm, rank, size = helper.get_mpi()


def _refresh_mpi():
    global MPI, comm, rank, size
    MPI, comm, rank, size = helper.get_mpi()
    return MPI, comm, rank, size

def tprint(label, t0):
    '''Per-step wall time, printed by rank 0 (flushed for live progress).'''
    if rank == 0:
        print(f"  [time] {label:<42s} {time.time() - t0:9.2f} s", flush=True)

def iprint(msg):
    '''Informational message, printed by rank 0, aligned with [time] lines.'''
    if rank == 0:
        print(f"  [info] {msg}", flush=True)

def cp_direct_solver(chkf, memlimit, openshell, solver='auto'):
    '''
    Build the coupled-perturbed matrix in memory and factorize it ONCE, so that
    every right-hand side is obtained by back-substitution instead of a
    separate CG run.

        closed shell :  M = cp_aa                       (nov_a x nov_a)
        open shell   :  M = [[cp_aa, cp_ab],            (nov x nov),
                             [cp_ab^T, cp_bb]]           nov = nov_a + nov_b

    The (i,a) -> i*nvir + a flattening of cp_* matches the .ravel() ordering of
    the right-hand sides, so no index juggling is needed.

    Returns (solve, nov_a, nov_b, info) where solve(B) accepts B of shape
    (nov, nrhs); solve is None when the dense matrix would exceed the memory
    budget, in which case the caller falls back to the iterative CG path.

    solver : 'auto'   dense if it fits the memory budget, else CG (default)
             'direct' force the dense path regardless of the budget
             'cg'     force the iterative path (for testing / benchmarking)
    '''
    if solver not in ('auto', 'direct', 'cg'):
        raise ValueError("solver must be 'auto', 'direct' or 'cg'")

    nocc_a = len(chkf['scf/occ_a'][()])
    nvir_a = len(chkf['scf/vir_a'][()])
    nov_a = nocc_a * nvir_a
    nov_b = 0
    if openshell:
        nov_b = len(chkf['scf/occ_b'][()]) * len(chkf['scf/vir_b'][()])
    nov = nov_a + nov_b

    # M plus its factor must fit: cho_factor keeps M intact (overwrite_a=False)
    # so that the LU fallback below can still use it.
    need_mb = 2.0 * nov * nov * 8 / 1024**2
    if solver == 'cg':
        return None, nov_a, nov_b, "iterative path requested by user"
    if need_mb > 0.7 * memlimit:
        if solver != 'direct':
            return None, nov_a, nov_b, f"dense M needs {need_mb:.0f} MB > budget"
        iprint(f"[warn] direct solver forced: allocating {need_mb:.0f} MB per "
               f"rank, above the {memlimit} MB budget")

    M = np.empty((nov, nov), dtype=np.float64)
    if rank == 0:
        M[:nov_a, :nov_a] = chkf['mat/cp_aa'][...].reshape(nov_a, nov_a)
        if openshell:
            Mab = chkf['mat/cp_ab'][...].reshape(nov_a, nov_b)
            M[:nov_a, nov_a:] = Mab
            M[nov_a:, :nov_a] = Mab.T
            M[nov_a:, nov_a:] = chkf['mat/cp_bb'][...].reshape(nov_b, nov_b)
            del Mab
    comm.Bcast(M, root=0)

    # Cholesky uses the lower triangle only, which is equivalent to symmetri-
    # zing M; the stored matrix is symmetric to ~1e-14 anyway (the triangles
    # are assembled independently), far below the CG tolerance it replaces.
    try:
        c_and_lower = cho_factor(M, lower=True, overwrite_a=False,
                                 check_finite=False)
        def solve(B):
            return cho_solve(c_and_lower, B, check_finite=False)
        kind = 'Cholesky'
    except LinAlgError:
        # M is not positive definite (e.g. a saddle-point reference); LU is
        # slower but works for any non-singular matrix.
        lu_and_piv = lu_factor(M, check_finite=False)
        def solve(B):
            return lu_solve(lu_and_piv, B, check_finite=False)
        kind = 'LU'
    return solve, nov_a, nov_b, f"{kind}, dim {nov}, {need_mb:.1f} MB"

def solve_rhs_batched(solve, get_rhs, put_sol, idx_list, nov, memlimit):
    '''
    Back-substitute many right-hand sides in column blocks, so that the
    temporary (nov x nrhs) buffers stay within the memory budget.
    '''
    if len(idx_list) == 0:
        return
    batch = max(1, int(0.1 * memlimit * 1024**2 / (16.0 * nov)))
    for k0 in range(0, len(idx_list), batch):
        chunk = idx_list[k0:k0 + batch]
        B = np.empty((nov, len(chunk)), dtype=np.float64)
        for c, i in enumerate(chunk):
            B[:, c] = get_rhs(i)
        X = solve(B)
        for c, i in enumerate(chunk):
            put_sol(i, X[:, c])

KRYLOV = 'auto'          # 'auto' | 'cg' | 'minres'; set by eval_acdft
_minres_warned = False   # so the fallback is announced once per rank

class KrylovStats:
    '''
    Per-stage statistics for the iterative solvers: iteration counts, the
    method actually used, and -- importantly -- the TRUE residual, which is not
    the quantity scipy reports.
    '''
    def __init__(self):
        self.reset()

    def reset(self):
        self.iters = []          # iterations per solve
        self.n_cg = 0            # solves finished by CG
        self.n_minres = 0        # solves finished by MINRES
        self.n_redo = 0          # CG claimed success but the true residual was bad
        self.n_retighten = 0     # MINRES stopped early; rtol tightened and rerun
        self.worst_resid = 0.0   # worst ||b - Mx|| / ||b|| over all solves

    def report(self, label):
        '''Reduce over ranks and print one summary line.'''
        it = comm.gather(self.iters, root=0)
        n = comm.gather((self.n_cg, self.n_minres, self.n_redo,
                         self.n_retighten), root=0)
        worst = comm.allreduce(self.worst_resid, op=MPI.MAX)
        if rank == 0:
            allit = [x for sub in it for x in sub]
            ncg = sum(a for a, b, c, d in n)
            nmr = sum(b for a, b, c, d in n)
            nrd = sum(c for a, b, c, d in n)
            nrt = sum(d for a, b, c, d in n)
            if allit:
                iprint(f"{label}: {len(allit)} solves, iterations "
                       f"min/mean/max = {min(allit)}/{sum(allit)/len(allit):.0f}/{max(allit)}"
                       f" | CG {ncg}, MINRES {nmr}"
                       + (f", redone {nrd}" if nrd else "")
                       + (f", retightened {nrt}" if nrt else "")
                       + f" | worst true residual {worst:.2e}")
        return 0

STATS = KrylovStats()

def report_definiteness(indefinite):
    '''
    Announce what the diagonal test found and which method follows from it.
    NOTE the asymmetry: a negative diagonal entry PROVES M is not positive
    definite, but a positive diagonal does not prove that it is -- hence
    "consistent with" below, and hence the CG-then-verify fallback.
    '''
    if indefinite:
        how = "MINRES" if KRYLOV in ('auto', 'minres') else "CG (forced by user)"
        iprint(f"M is not SPD (negative diagonal entries) -> {how}")
    else:
        if KRYLOV == 'auto':
            how = "CG, residual-checked, MINRES as fallback"
        else:
            how = f"{KRYLOV.upper()} (forced by user)"
        iprint(f"M is consistent with SPD (positive diagonal) -> {how}")
    return 0

def run_krylov(op, rhs, prec_op, indefinite=False):
    '''
    Solve M x = rhs iteratively.

    Conjugate gradient is only valid for symmetric POSITIVE DEFINITE M. For
    broken-symmetry and DeltaSCF references M is frequently indefinite -- the
    direct path reports LU rather than Cholesky on exactly those systems --
    and CG then has no convergence guarantee: it typically stagnates until
    maxiter, at which point the run aborts (non-convergence is fatal). MINRES
    is the correct Krylov method for symmetric indefinite systems.

      'auto'   CG first (cheaper per iteration); if it fails to converge,
               retry the same system with MINRES
      'cg'     CG only
      'minres' MINRES only

    NOTE: MINRES requires a positive-definite preconditioner, which is why
    cg_prec_* uses 1/|d| rather than 1/d. For SPD M the two are identical,
    since a positive-definite matrix has a positive diagonal.
    '''
    global _minres_warned
    CG_RTOL = 1e-7
    CG_ATOL = 1e-10
    CG_MAXITER = 1000
    # scipy's MINRES stops on a criterion scaled by estimates of ||A|| and
    # ||y||, NOT on ||r||/||b|| the way CG does, so a requested rtol does not
    # translate directly into a true relative residual -- and the gap widens
    # with dim(M). A single fixed rtol therefore cannot be trusted: instead
    # verify the true residual after each solve and, if it falls short, tighten
    # rtol and rerun. MINRES is nowhere near maxiter, so this costs a few extra
    # iterations rather than a wrong answer.
    MR_RTOL = 0.1 * CG_RTOL      # starting tolerance
    MR_ACCEPT = 10 * CG_RTOL     # true residual we are willing to accept
    MR_RETRY = 3                 # tighten-and-rerun attempts before giving up

    nb = np.linalg.norm(rhs)
    if nb == 0.0:
        return np.zeros_like(rhs, dtype=np.float64), 0

    def resid_vec_and_norm(x):
        '''Return (b - Mx, ||b - Mx|| / ||b||): the residual scipy does NOT report.'''
        r = rhs - op.matvec(x)
        return r, np.linalg.norm(r) / nb

    def _count():
        box = [0]
        def cb(*args):
            box[0] += 1
        return box, cb

    # A negative diagonal entry proves M is indefinite (a positive-definite
    # matrix has a positive diagonal), so skip a CG run that cannot be trusted.
    # The converse does not hold, hence the CG-then-MINRES fallback below.
    use_cg = KRYLOV == 'cg' or (KRYLOV == 'auto' and not indefinite)

    if use_cg:
        box, cb = _count()
        try:
            sol, info = cg(op, rhs, M=prec_op, rtol=CG_RTOL, atol=CG_ATOL,
                           maxiter=CG_MAXITER, callback=cb)
        except TypeError:      # scipy < 1.12 spells rtol as tol
            sol, info = cg(op, rhs, M=prec_op, tol=CG_RTOL, atol=CG_ATOL,
                           maxiter=CG_MAXITER, callback=cb)
        # scipy reports the RECURSIVELY UPDATED residual, which can drift from
        # the truth on indefinite systems -- CG can return info=0 while the
        # real residual is large. Verify it explicitly.
        _, res = resid_vec_and_norm(sol)
        STATS.worst_resid = max(STATS.worst_resid, res)
        if info == 0 and res <= 10 * CG_RTOL:
            STATS.iters.append(box[0]); STATS.n_cg += 1
            return sol, info
        if KRYLOV == 'cg':                       # user forced CG: report as is
            STATS.iters.append(box[0]); STATS.n_cg += 1
            return sol, (info if info != 0 else 1)
        if info == 0:
            STATS.n_redo += 1
        if not _minres_warned:
            _minres_warned = True
            why = ("its reported residual was not the true one"
                   if info == 0 else "it did not converge")
            print(f"  [warn] rank {rank}: CG rejected ({why}) -> switching to "
                  "MINRES (M is not positive definite, which is expected for "
                  "broken-symmetry / DeltaSCF references)", flush=True)

    # Defect-correction (iterative refinement) MINRES loop: on retry, solve
    # M dx = r where r = b - M sol and update sol += dx instead of restarting
    # from x0 = 0.
    rtol_mr = MR_RTOL
    iters = 0
    sol = np.zeros_like(rhs, dtype=np.float64)
    r_vec = rhs
    res = 1.0
    info = 0
    for attempt in range(MR_RETRY + 1):
        box, cb = _count()
        try:
            dx, info = minres(op, r_vec, M=prec_op, rtol=rtol_mr,
                              maxiter=CG_MAXITER, callback=cb)
        except TypeError:      # older scipy: tol, and no atol argument
            dx, info = minres(op, r_vec, M=prec_op, tol=rtol_mr,
                              maxiter=CG_MAXITER, callback=cb)
        iters += box[0]
        cand = sol + dx if attempt > 0 else dx
        cand_r, cand_res = resid_vec_and_norm(cand)
        if attempt == 0 or cand_res <= res:
            sol, r_vec, res = cand, cand_r, cand_res
        if res <= MR_ACCEPT or box[0] >= CG_MAXITER or attempt == MR_RETRY:
            break
        rtol_mr = max(0.1 * rtol_mr, 1e-12)
        STATS.n_retighten += 1

    STATS.worst_resid = max(STATS.worst_resid, res)
    STATS.iters.append(iters); STATS.n_minres += 1
    # The TRUE residual is the authority, in both directions: accept a solve
    # scipy flagged if ||b-Mx||/||b|| is actually fine, and reject one it
    # called converged if it is not.
    if res > MR_ACCEPT:
        info = info if info != 0 else 1
    elif info != 0:
        info = 0
    return sol, info

def atomovlp(filename, mol, coords, aoval_opt, natm, occ, vir, degmo, mocoef, weights, wgt, memlimit, spin='a'):
    nocc = len(occ)
    nvir = len(vir)
    nmo = nocc + nvir
    npts = coords.shape[0]
    gblk = max(64, min(8192, int(0.4 * memlimit * 1024**2 / 8 / max(nmo, mocoef.shape[0], 1)),
                       max(64, npts // max(1, 4 * size))))

    if natm * max(1, nocc * nvir + nmo) * 8 / 1024**2 < 0.3 * memlimit:
        acc_a = np.zeros((natm, nocc, nvir), dtype=np.float64)
        acc_f = np.zeros((natm, nmo), dtype=np.float64)
        for b_idx, p0 in enumerate(range(0, npts, gblk)):
            if b_idx % size != rank:
                continue
            p1 = min(p0 + gblk, npts)
            ao_b = aoval_opt[p0:p1] if aoval_opt is not None else dft.numint.eval_ao(mol, coords[p0:p1], deriv=0)
            mo_b = lib.dot(ao_b, mocoef)
            W_all = weights[p0:p1, None] * wgt[p0:p1, :]
            acc_f += lib.dot(W_all.T, mo_b * mo_b)
            if nocc > 0 and nvir > 0:
                Co_b = np.ascontiguousarray(mo_b[:, occ])
                Cv_b = np.ascontiguousarray(mo_b[:, vir])
                for k in range(natm):
                    acc_a[k] += lib.dot((Co_b * W_all[:, k:k + 1]).T, Cv_b)
        tot_a = np.empty_like(acc_a)
        tot_f = np.empty_like(acc_f)
        comm.Allreduce(acc_a, tot_a, op=MPI.SUM)
        comm.Allreduce(acc_f, tot_f, op=MPI.SUM)
        for i in range(nmo):
            deg = int(degmo[i])
            if deg >= 2:
                end = min(i + deg, nmo)
                tot_f[:, i:end] = np.mean(tot_f[:, i:end], axis=1, keepdims=True)
        chkf = helper.open_h5(filename, 'a', comm=comm)
        aom = chkf['mat/aom_' + spin]
        ffaom = chkf['mat/ffaom_' + spin]
        for k in range(natm):
            if k % size != rank:
                continue
            aom[k] = tot_a[k]
            ffaom[k] = tot_f[k]
        chkf.flush()
        comm.Barrier()
        chkf.close()
        return 0

    chkf = helper.open_h5(filename, 'a', comm=comm)
    aom = chkf['mat/aom_' + spin]
    ffaom = chkf['mat/ffaom_' + spin]
    my_atoms = [k for k in range(natm) if k % size == rank]
    acc_a_my = np.zeros((len(my_atoms), nocc, nvir), dtype=np.float64)
    acc_f_my = np.zeros((len(my_atoms), nmo), dtype=np.float64)
    for p0 in range(0, npts, gblk):
        p1 = min(p0 + gblk, npts)
        ao_b = aoval_opt[p0:p1] if aoval_opt is not None else dft.numint.eval_ao(mol, coords[p0:p1], deriv=0)
        mo_b = lib.dot(ao_b, mocoef)
        if my_atoms:
            W_my = weights[p0:p1, None] * wgt[p0:p1][:, my_atoms]
            acc_f_my += lib.dot(W_my.T, mo_b * mo_b)
            if nocc > 0 and nvir > 0:
                Co_b = np.ascontiguousarray(mo_b[:, occ])
                Cv_b = np.ascontiguousarray(mo_b[:, vir])
                for idx_k in range(len(my_atoms)):
                    acc_a_my[idx_k] += lib.dot((Co_b * W_my[:, idx_k:idx_k + 1]).T, Cv_b)
    for idx_k, k in enumerate(my_atoms):
        aom[k] = acc_a_my[idx_k]
        ffaom[k] = acc_f_my[idx_k]
    chkf.flush()   # sync: averaging below reads rows written by other ranks
    comm.Barrier()
    for i in range(nmo):
        if i % size != rank:
            continue
        deg = degmo[i]
        if deg >= 2:
            count = int(deg) - 1
            start = i
            end = min(i + count + 1, nmo)
            ffaom[:, start:end] = np.mean(ffaom[:, start:end], axis=1, keepdims=True)
    chkf.flush()
    comm.Barrier()
    chkf.close()
    return 0

def mat_aom(filename, memlimit):
    mol = helper.load_mol_mpi(filename, comm)
    chkf = helper.open_h5(filename, 'a', comm=comm)
    natom = int(chkf['scf/natom'][()])
    coords = chkf['scf/coords'][:, :]
    weights = chkf['scf/weights'][:]
    wgt = chkf['scf/wgt'][:, :]
    aoval_opt = chkf['scf/aoval'][:, :] if 'aoval' in chkf['scf'] else None
    occ_a = chkf['scf/occ_a'][()]
    vir_a = chkf['scf/vir_a'][()]
    mocoef_a = chkf['scf/mocoef_a'][:, :]
    degmo_a = chkf['scf/degmo_a'][:]
    if chkf['scf/wfntyp'][()] == b'U':
        occ_b = chkf['scf/occ_b'][()]
        vir_b = chkf['scf/vir_b'][()]
        mocoef_b = chkf['scf/mocoef_b'][:, :]
        degmo_b = chkf['scf/degmo_b'][:]
    else:
        occ_b = None
        vir_b = None
        mocoef_b = None
        degmo_b = None
    chkf.close()

    atomovlp(filename, mol, coords, aoval_opt, natom, occ_a, vir_a, degmo_a, mocoef_a, weights, wgt, memlimit, spin='a')
    if occ_b is not None and vir_b is not None:
        atomovlp(filename, mol, coords, aoval_opt, natom, occ_b, vir_b, degmo_b, mocoef_b, weights, wgt, memlimit, spin='b')
    return 0

def ao2mo_block(filename, mocoef_a, mocoef_b, batch_mo, batch_ao, stype):

    chkf = helper.open_h5(filename, 'a', comm=comm)

    assert mocoef_a.shape == mocoef_b.shape
    nao, nmo = mocoef_a.shape

    ijkl = chkf["mat/eri"]
    pqrs = chkf[f'mat/pqrs_{stype}']

    t0 = time.time()
    pq_blocks = np.array([(p, min(p + batch_mo, nmo), q, min(q + batch_mo, nmo)) 
                          for p in range(0, nmo, batch_mo) for q in range(0, nmo, batch_mo)])
    ij_blocks = np.array([(i, min(i + batch_ao, nao)) for i in range(0, nao, batch_ao)])
    
    for idx, (p0, p1, q0, q1) in enumerate(pq_blocks):
        if idx % size != rank:
            continue
        # ---------- (i,j) -> (p,q), accumulated over ALL AO blocks ----------
        # The (k,l) -> (r,s) half does not depend on the AO blocking, so it is
        # done ONCE on the accumulated pqkl instead of once per (i,j) block pair.
        # NB: assign on the first block pair and accumulate in place afterwards.
        # Pre-allocating zeros and always using += costs one extra full-size
        # allocation plus a read-modify-write pass, which is pure overhead in
        # the common case of a single AO block (batch_ao == nao).
        pqkl = None
        for (i0, i1) in ij_blocks:
            Ci = mocoef_a[i0:i1, p0:p1]      # (i,p)
            for (j0, j1) in ij_blocks:
                Cj = mocoef_a[j0:j1, q0:q1]  # (j,q)
                eri_ij = ijkl[i0:i1, j0:j1, :, :]  # (i,j,k,l)
                contrib = np.einsum("ijkl,ip,jq->pqkl", eri_ij, Ci, Cj, optimize=True)
                if pqkl is None:
                    pqkl = contrib
                else:
                    pqkl += contrib
        # ---------- (k,l) -> (r,s), ONCE on the accumulated pqkl ----------
        # einsum's optimizer beats an explicit tensordot pair here: tensordot
        # must physically transpose the full array to reach dgemm, while einsum
        # picks a cheaper path.
        pqrs[p0:p1, q0:q1, :, :] = np.einsum("pqkl,kr,ls->pqrs", pqkl,
                                             mocoef_b, mocoef_b, optimize=True)
    tprint(f'AO to MO transformation ({stype})', t0)
    comm.Barrier()
    chkf.close()
    return 0

def pqrs_row(pqrs, i, nmo):
    '''
    One (p = i) row of the transformed integrals as an (nmo, nmo, nmo) array,
    for either storage layout:
      - PySCF ao2mo (compact=False) writes 2D (nmo^2, nmo^2)
      - the internal transformation writes 4D (nmo, nmo, nmo, nmo)
    Both hold the same row-major data, so the 2D case is a reshape.
    '''
    if pqrs.ndim == 2:
        return np.asarray(pqrs[i * nmo:(i + 1) * nmo, :]).reshape(nmo, nmo, nmo)
    return np.asarray(pqrs[i])

def pqrs_diag_slices(pqrs, i, nmo):
    '''
    The only two (nmo, nmo) slices mat_orbs needs for orbital i:
        s_ii[r,s] = (ii|rs)      s_ix[q,s] = (iq|is)
    For the 2D PySCF layout these are read directly -- O(nmo^2) elements
    instead of the O(nmo^3) full row.  For the 4D layout the whole row lives
    in one chunk anyway, so it is read once and sliced in memory.
    '''
    if pqrs.ndim == 2:
        s_ii = np.asarray(pqrs[i * nmo + i, :]).reshape(nmo, nmo)
        s_ix = np.asarray(pqrs[i * nmo:(i + 1) * nmo, i * nmo:(i + 1) * nmo])
        return s_ii, s_ix
    R = pqrs[i]
    return R[i], R[:, i, :]

def pqrs_ab_slices(pqrs, p, nmo, need_D):
    '''
    For the ab/ba pass: s_pp[r,s] = (pp|rs) and, when needed,
    D[q,i] = (pq|ii) -- the diagonal over the last index pair.
    In 2D the diagonal is a strided column selection, again O(nmo^2).
    '''
    if pqrs.ndim == 2:
        s_pp = np.asarray(pqrs[p * nmo + p, :]).reshape(nmo, nmo)
        if not need_D:
            return s_pp, None
        dcols = np.arange(nmo) * (nmo + 1)          # col index of (i i)
        D = np.asarray(pqrs[p * nmo:(p + 1) * nmo, dcols])
        return s_pp, D
    R = np.asarray(pqrs[p])
    if not need_D:
        return R[p], None
    return R[p], np.diagonal(R, axis1=1, axis2=2)

def ao2mo_pyscf(filename):
    '''
    AO->MO transformation via PySCF's outcore ao2mo: 8-fold permutation
    symmetry, C implementation, and the AO integrals are generated on the fly
    (so mat/eri is never needed at all). Threading adds almost nothing, so this
    runs on rank 0 while the other ranks wait.
    '''
    t0 = time.time()
    comm.Barrier()          # nobody may hold the file open when rank 0 writes

    def _run_rank0():
        mol = lib.chkfile.load_mol(filename)
        with h5py.File(filename, 'a') as chkf:
            mocoef_a = chkf['scf/mocoef_a'][:, :]
            openshell = chkf['scf/wfntyp'][()] == b'U'
            mocoef_b = chkf['scf/mocoef_b'][:, :] if openshell else None
            grp = chkf['mat']
            for name in ('pqrs_aa', 'pqrs_ab', 'pqrs_bb'):
                if name in grp:
                    del grp[name]
            ts = time.time()
            pyscf_ao2mo.kernel(mol, mocoef_a, grp, dataname='pqrs_aa', compact=False)
            tprint('AO to MO transformation (aa)', ts)
            if openshell:
                ts = time.time()
                pyscf_ao2mo.kernel(mol, (mocoef_a, mocoef_a, mocoef_b, mocoef_b),
                                   grp, dataname='pqrs_ab', compact=False)
                tprint('AO to MO transformation (ab)', ts)
                ts = time.time()
                pyscf_ao2mo.kernel(mol, mocoef_b, grp, dataname='pqrs_bb', compact=False)
                tprint('AO to MO transformation (bb)', ts)
        return 0

    helper.run_on_rank0(comm, _run_rank0, bcast_result=False)
    tprint('AO to MO transformation (PySCF)', t0)
    return 0

def ao2mo(filename, memlimit):

    chkf = helper.open_h5(filename, 'a', comm=comm)
    nmo = chkf['scf/nmo'][()]
    mocoef_a = chkf['scf/mocoef_a'][:, :]
    if chkf['scf/wfntyp'][()] == b'U':
        mocoef_b = chkf['scf/mocoef_b'][:, :]
    else:
        mocoef_b = None
    chkf.close()

    # Memory accounting (doubles per rank), stated explicitly:
    #   per (p,q) block : pqkl (nao^2) + pqrl (nao*nmo) + pqrs (nmo^2)
    #   per (i,j) block : one eri slab (nao^2)
    # Two thirds of the budget go to the (p,q) buffers, one third to the eri
    # slab.
    nao = mocoef_a.shape[0]
    budget = 0.8 * memlimit * 1024 * 1024 / 8
    batch_mo = max(1, min(int(np.sqrt(0.67 * budget / (nao*nao + nao*nmo + nmo*nmo))), nmo))
    batch_ao = max(1, min(int(np.sqrt(0.33 * budget / (nao*nao))), nao))
    mb_pq = batch_mo**2 * (nao*nao + nao*nmo + nmo*nmo) * 8 / 1024**2
    mb_ij = batch_ao**2 * nao*nao * 8 / 1024**2
    iprint(f"ao2mo batches: batch_mo = {batch_mo} / {nmo} ({mb_pq:.0f} MB), "
           f"batch_ao = {batch_ao} / {nao} ({mb_ij:.0f} MB), "
           f"eri passes = {max(1, -(-nmo // batch_mo))**2}")
    comm.Barrier()

    ao2mo_block(filename, mocoef_a, mocoef_a, batch_mo, batch_ao, stype='aa')
    if mocoef_b is not None:
        ao2mo_block(filename, mocoef_a, mocoef_b, batch_mo, batch_ao, stype='ab')
        ao2mo_block(filename, mocoef_b, mocoef_b, batch_mo, batch_ao, stype='bb')
    comm.Barrier()

    return 0

def mat_cp_add_jk(filename, memlimit=800):
    with h5py.File(filename, 'r') as chkf:
        alpha = chkf['scf/dfa_xx'][()]
        occ_a = chkf['scf/occ_a'][()]
        vir_a = chkf['scf/vir_a'][()]
        nmo = int(chkf['scf/nmo'][()])
        openshell = chkf['scf/wfntyp'][()] == b'U'
        occ_b = chkf['scf/occ_b'][()] if openshell else None
        vir_b = chkf['scf/vir_b'][()] if openshell else None
    coef = 2 if openshell else 4
    comm.Barrier()

    # PySCF's ao2mo stores pqrs with 2D chunks (nmo, nmo). Under driver='mpio'
    # HDF5 disables its chunk cache, which turns reading one (nmo, nmo^2) row
    # into nmo^2 separate NFS/POSIX reads. Reading pqrs in a separate read-only
    # serial handle with a row-sized chunk cache and writing disjoint cp rows in
    # a barrier-separated mpio phase avoids both the uncached reads and mixed
    # open drivers on the same file.
    rdcc = min(512 * 1024**2, max(64 * 1024**2, 2 * nmo * nmo * nmo * 8))

    def _fill_block(pqrs_name, cp_name, occ_i, vir_i, occ_j, vir_j, use_k):
        my_items = [(idx, int(i)) for idx, i in enumerate(occ_i) if idx % size == rank]
        row_bytes = max(1, len(vir_i) * len(occ_j) * len(vir_j) * 8)
        max_rows = max(1, int(0.4 * memlimit * 1024**2 // row_bytes))
        nsteps = comm.allreduce((len(my_items) + max_rows - 1) // max_rows, op=MPI.MAX)
        for step in range(max(1, nsteps)):
            sub = my_items[step * max_rows:(step + 1) * max_rows]
            buf = []
            if sub:
                with h5py.File(filename, 'r', rdcc_nbytes=rdcc, rdcc_nslots=100003, rdcc_w0=0.0) as fr:
                    pqrs = fr[pqrs_name]
                    for idx, i in sub:
                        slab = pqrs_row(pqrs, i, nmo)[None]
                        if use_k:
                            combined = coef * slab - alpha * slab.transpose(0, 3, 2, 1) - alpha * slab.transpose(0, 2, 1, 3)
                        else:
                            combined = 2 * slab
                        buf.append((idx, combined[:, vir_i[:, None, None], occ_j[None, :, None], vir_j[None, None, :]][0]))
            comm.Barrier()
            with helper.open_h5(filename, 'a', comm=comm) as fw:
                mat_cp = fw[cp_name]
                for idx, row_arr in buf:
                    mat_cp[idx, :, :, :] = row_arr
            comm.Barrier()

    _fill_block('mat/pqrs_aa', 'mat/cp_aa', occ_a, vir_a, occ_a, vir_a, use_k=True)
    if openshell and occ_b is not None and vir_b is not None:
        _fill_block('mat/pqrs_ab', 'mat/cp_ab', occ_a, vir_a, occ_b, vir_b, use_k=False)
        _fill_block('mat/pqrs_bb', 'mat/cp_bb', occ_b, vir_b, occ_b, vir_b, use_k=True)
    return 0

def mat_cp_add_epsilon(filename):
    # Open file
    chkf = helper.open_h5(filename, 'a', comm=comm)
    occ_a = chkf['scf/occ_a'][()]
    vir_a = chkf['scf/vir_a'][()]
    moene_a = chkf['scf/moene_a'][:]
    if chkf['scf/wfntyp'][()] == b'U':
        occ_b = chkf['scf/occ_b'][()]
        vir_b = chkf['scf/vir_b'][()]
        moene_b = chkf['scf/moene_b'][:]
    else:
        occ_b = None
        vir_b = None
        moene_b = None

    # Add energy difference to alpha spin.
    # The (i,a),(i,a) diagonal of one occupied row lives entirely inside the
    # (1, nvir, nocc, nvir) chunk of that row, so it is fetched, updated and
    # written back in ONE hyperslab rather than element by element (the chunk
    # cache is disabled under the mpio driver, so single-element writes each
    # force a whole-chunk read-modify-write).
    mat_cp_aa = chkf['mat/cp_aa']
    dia_a = np.arange(len(vir_a))
    for idx_i, i in enumerate(occ_a):
        if idx_i % size != rank:
            continue
        sub = mat_cp_aa[idx_i, :, idx_i, :]                  # (nvir_a, nvir_a)
        # left-to-right, i.e. (tmp + eps_a) - eps_i; "+= (eps_a - eps_i)" would
        # re-associate and shift the last bit
        sub[dia_a, dia_a] = sub[dia_a, dia_a] + moene_a[vir_a] - moene_a[i]
        mat_cp_aa[idx_i, :, idx_i, :] = sub

    # Add energy difference to beta spin
    if moene_b is not None:
        mat_cp_bb = chkf['mat/cp_bb']
        dia_b = np.arange(len(vir_b))
        for idx_i, i in enumerate(occ_b):
            if idx_i % size != rank:
                continue
            sub = mat_cp_bb[idx_i, :, idx_i, :]              # (nvir_b, nvir_b)
            sub[dia_b, dia_b] = sub[dia_b, dia_b] + moene_b[vir_b] - moene_b[i]
            mat_cp_bb[idx_i, :, idx_i, :] = sub
    comm.Barrier()
    chkf.close()
    return 0

def _mo_xi_ov_and_diag(ao_blk, mocoef, occ, vir, nvar, need_ov=True, need_diag=False, occ_slice=None):
    """
    Build Cartesian GGA density-variable tensors `Xi_ov` `(nvar, b, nov_eff)` for
    `(occ, vir)` pairs and `Xi_diag` `(nvar, b, nmo)` for diagonal MOs `f` on
    a streamed `deriv=1` AO grid block `ao_blk` `(4, b, nao)`.
    """
    b = ao_blk.shape[-2]
    nao, nmo = mocoef.shape
    occ_use = occ if occ_slice is None else occ[occ_slice]
    nocc_u, nvir = len(occ_use), len(vir)
    nov_u = nocc_u * nvir

    mo_all = lib.dot(np.ascontiguousarray(ao_blk).reshape(4 * b, nao), mocoef).reshape(4, b, nmo)
    mo0 = mo_all[0]
    mog = mo_all[1:4]
    Xi_ov = None
    if need_ov:
        if nov_u == 0:
            Xi_ov = np.zeros((nvar, b, 0), dtype=np.float64)
        else:
            Xi_ov = np.empty((nvar, b, nov_u), dtype=np.float64)
            Co0 = np.ascontiguousarray(mo0[:, occ_use])
            Cv0 = np.ascontiguousarray(mo0[:, vir])
            Xi_ov[0] = (Co0[:, :, None] * Cv0[:, None, :]).reshape(b, nov_u)
            for c in range(3):
                Cog = np.ascontiguousarray(mog[c][:, occ_use])
                Cvg = np.ascontiguousarray(mog[c][:, vir])
                Xi_ov[c + 1] = (
                    Cog[:, :, None] * Cv0[:, None, :] + Co0[:, :, None] * Cvg[:, None, :]
                ).reshape(b, nov_u)

    Xi_diag = None
    if need_diag:
        Xi_diag = np.empty((nvar, b, nmo), dtype=np.float64)
        Xi_diag[0] = mo0 * mo0
        Xi_diag[1:4] = 2.0 * mo0[None, :, :] * mog
    return Xi_ov, Xi_diag


def _scale_xi_left(wf_xy, Xi_left):
    """
    Contract `wf_xy` `(nvar, nvar, b)` over left variable `x` with `Xi_left`
    `(nvar, b, N_left)`, returning `W_left` `(nvar, b, N_left)`.
    """
    wf_t = np.ascontiguousarray(wf_xy.transpose(2, 1, 0))
    xi_t = np.ascontiguousarray(Xi_left.transpose(1, 0, 2))
    return np.ascontiguousarray(np.matmul(wf_t, xi_t).transpose(1, 0, 2))


def add_fxc_aa(filename, mol, coords, aoval_opt, mocoef, fxc, weights, occ, vir, batch, memlimit, spin='aa'):
    if spin not in ('aa', 'bb'):
        raise ValueError("spin must be 'aa' or 'bb'")

    chkf = helper.open_h5(filename, 'a', comm=comm)
    coef = 2.0 if 'cp_ab' in chkf['mat'] else 4.0

    # (ia|f_xc|jb) = sum_p w_p f_xc(p) [phi_i phi_a](p) [phi_j phi_b](p)
    # is a single GEMM once the orbital-pair matrix A[p, ia] is formed:
    #     K = A_i^T diag(w f_xc) A
    nocc, nvir = len(occ), len(vir)
    nov = nocc * nvir
    mat_cp = chkf[f'mat/cp_{spin}']
    npts = coords.shape[0]
    is_gga = fxc.ndim == 3
    nvar = int(fxc.shape[0]) if is_gga else 1
    fw = None if is_gga else (fxc * weights)

    gblk = max(64, min(2048, int(0.35 * memlimit * 1024**2 / max(8, 8 * nvar * max(nov, mocoef.shape[1]))),
                       max(64, npts // max(1, 4 * size))))
    i_blocks = []
    for part in np.array_split(np.arange(nocc), min(size, nocc)):
        if len(part) == 0:
            continue
        p0_i, p1_i = int(part[0]), int(part[-1]) + 1
        for s0 in range(p0_i, p1_i, batch):
            i_blocks.append((s0, min(s0 + batch, p1_i)))

    if nov * nov * 8 / 1024**2 < 0.3 * memlimit:
        acc = np.zeros((nov, nov), dtype=np.float64)
        for k, p0 in enumerate(range(0, npts, gblk)):
            if k % size != rank:
                continue
            p1 = min(p0 + gblk, npts)
            b = p1 - p0
            if is_gga:
                ao_b = dft.numint.eval_ao(mol, coords[p0:p1], deriv=1)
                Xi_ov, _ = _mo_xi_ov_and_diag(ao_b, mocoef, occ, vir, nvar, need_ov=True, need_diag=False)
                wf_xy = fxc[:, :, p0:p1] * weights[None, None, p0:p1]
                W_ov = _scale_xi_left(wf_xy, Xi_ov)
                lib.dot(W_ov.reshape(nvar * b, nov).T, Xi_ov.reshape(nvar * b, nov), alpha=1.0, c=acc, beta=1.0)
            else:
                ao_b = aoval_opt[p0:p1] if aoval_opt is not None else dft.numint.eval_ao(mol, coords[p0:p1], deriv=0)
                mo_b = lib.dot(ao_b, mocoef)
                Co_b = np.ascontiguousarray(mo_b[:, occ])
                Cv_b = np.ascontiguousarray(mo_b[:, vir])
                A = (Co_b[:, :, None] * Cv_b[:, None, :]).reshape(b, nov)
                lib.dot((A * fw[p0:p1, None]).T, A, alpha=1.0, c=acc, beta=1.0)
        tot = np.empty_like(acc)
        comm.Allreduce(acc, tot, op=MPI.SUM)
        for idx, (i0, i1) in enumerate(i_blocks):
            if idx % size != rank:
                continue
            mat_cp[i0:i1, :, :, :] = (mat_cp[i0:i1, :, :, :]
                + coef * tot[i0 * nvir:i1 * nvir].reshape(i1 - i0, nvir, nocc, nvir))
    else:
        for idx, (i0, i1) in enumerate(i_blocks):
            if idx % size != rank:
                continue
            nov_sub = (i1 - i0) * nvir
            acc = np.zeros((nov_sub, nov), dtype=np.float64)
            for p0 in range(0, npts, gblk):
                p1 = min(p0 + gblk, npts)
                b = p1 - p0
                if is_gga:
                    ao_b = dft.numint.eval_ao(mol, coords[p0:p1], deriv=1)
                    Xi_all, _ = _mo_xi_ov_and_diag(ao_b, mocoef, occ, vir, nvar, need_ov=True, need_diag=False)
                    Xi_sub = np.ascontiguousarray(Xi_all[:, :, i0 * nvir:i1 * nvir])
                    wf_xy = fxc[:, :, p0:p1] * weights[None, None, p0:p1]
                    W_sub = _scale_xi_left(wf_xy, Xi_sub)
                    lib.dot(W_sub.reshape(nvar * b, nov_sub).T, Xi_all.reshape(nvar * b, nov), alpha=1.0, c=acc, beta=1.0)
                else:
                    ao_b = aoval_opt[p0:p1] if aoval_opt is not None else dft.numint.eval_ao(mol, coords[p0:p1], deriv=0)
                    mo_b = lib.dot(ao_b, mocoef)
                    Co_b = np.ascontiguousarray(mo_b[:, occ])
                    Cv_b = np.ascontiguousarray(mo_b[:, vir])
                    A = (Co_b[:, :, None] * Cv_b[:, None, :]).reshape(b, nov)
                    lib.dot((A[:, i0 * nvir:i1 * nvir] * fw[p0:p1, None]).T, A, alpha=1.0, c=acc, beta=1.0)
            mat_cp[i0:i1, :, :, :] = (mat_cp[i0:i1, :, :, :]
                                      + coef * acc.reshape(i1 - i0, nvir, nocc, nvir))

    comm.Barrier()
    chkf.close()
    return 0

def add_fxc_ab(filename, mol, coords, aoval_opt, mocoef_a, mocoef_b, fxc, weights, occ_a, vir_a, occ_b, vir_b, batch, memlimit):
    chkf = helper.open_h5(filename, 'a', comm=comm)

    nocc_a, nvir_a = len(occ_a), len(vir_a)
    nocc_b, nvir_b = len(occ_b), len(vir_b)
    nov_a = nocc_a * nvir_a
    nov_b = nocc_b * nvir_b
    mat_cp = chkf['mat/cp_ab']
    npts = coords.shape[0]
    is_gga = fxc.ndim == 3
    nvar = int(fxc.shape[0]) if is_gga else 1
    fw = None if is_gga else (fxc * weights)

    gblk = max(64, min(2048, int(0.35 * memlimit * 1024**2 / max(8, 8 * nvar * max(nov_a, nov_b, mocoef_a.shape[1]))),
                       max(64, npts // max(1, 4 * size))))
    i_blocks = []
    for part in np.array_split(np.arange(nocc_a), min(size, nocc_a)):
        if len(part) == 0:
            continue
        p0_i, p1_i = int(part[0]), int(part[-1]) + 1
        for s0 in range(p0_i, p1_i, batch):
            i_blocks.append((s0, min(s0 + batch, p1_i)))

    if nov_a * nov_b * 8 / 1024**2 < 0.3 * memlimit:
        acc = np.zeros((nov_a, nov_b), dtype=np.float64)
        for k, p0 in enumerate(range(0, npts, gblk)):
            if k % size != rank:
                continue
            p1 = min(p0 + gblk, npts)
            b = p1 - p0
            if is_gga:
                ao_b = dft.numint.eval_ao(mol, coords[p0:p1], deriv=1)
                Xi_a, _ = _mo_xi_ov_and_diag(ao_b, mocoef_a, occ_a, vir_a, nvar, need_ov=True, need_diag=False)
                Xi_b, _ = _mo_xi_ov_and_diag(ao_b, mocoef_b, occ_b, vir_b, nvar, need_ov=True, need_diag=False)
                wf_xy = fxc[:, :, p0:p1] * weights[None, None, p0:p1]
                W_a = _scale_xi_left(wf_xy, Xi_a)
                lib.dot(W_a.reshape(nvar * b, nov_a).T, Xi_b.reshape(nvar * b, nov_b), alpha=1.0, c=acc, beta=1.0)
            else:
                ao_b = aoval_opt[p0:p1] if aoval_opt is not None else dft.numint.eval_ao(mol, coords[p0:p1], deriv=0)
                mo_a = lib.dot(ao_b, mocoef_a)
                mo_b = lib.dot(ao_b, mocoef_b)
                Aa = (mo_a[:, occ_a, None] * mo_a[:, None, vir_a]).reshape(b, nov_a)
                Ab = (mo_b[:, occ_b, None] * mo_b[:, None, vir_b]).reshape(b, nov_b)
                lib.dot((Aa * fw[p0:p1, None]).T, Ab, alpha=1.0, c=acc, beta=1.0)
        tot = np.empty_like(acc)
        comm.Allreduce(acc, tot, op=MPI.SUM)
        for idx, (i0, i1) in enumerate(i_blocks):
            if idx % size != rank:
                continue
            mat_cp[i0:i1, :, :, :] = (mat_cp[i0:i1, :, :, :]
                + 2.0 * tot[i0 * nvir_a:i1 * nvir_a].reshape(i1 - i0, nvir_a, nocc_b, nvir_b))
    else:
        for idx, (i0, i1) in enumerate(i_blocks):
            if idx % size != rank:
                continue
            nov_sub = (i1 - i0) * nvir_a
            acc = np.zeros((nov_sub, nov_b), dtype=np.float64)
            for p0 in range(0, npts, gblk):
                p1 = min(p0 + gblk, npts)
                b = p1 - p0
                if is_gga:
                    ao_b = dft.numint.eval_ao(mol, coords[p0:p1], deriv=1)
                    Xi_ai, _ = _mo_xi_ov_and_diag(ao_b, mocoef_a, occ_a, vir_a, nvar, need_ov=True, need_diag=False, occ_slice=slice(i0, i1))
                    Xi_b, _ = _mo_xi_ov_and_diag(ao_b, mocoef_b, occ_b, vir_b, nvar, need_ov=True, need_diag=False)
                    wf_xy = fxc[:, :, p0:p1] * weights[None, None, p0:p1]
                    W_ai = _scale_xi_left(wf_xy, Xi_ai)
                    lib.dot(W_ai.reshape(nvar * b, nov_sub).T, Xi_b.reshape(nvar * b, nov_b), alpha=1.0, c=acc, beta=1.0)
                else:
                    ao_b = aoval_opt[p0:p1] if aoval_opt is not None else dft.numint.eval_ao(mol, coords[p0:p1], deriv=0)
                    mo_a = lib.dot(ao_b, mocoef_a)
                    mo_b = lib.dot(ao_b, mocoef_b)
                    Ai = (mo_a[:, occ_a[i0:i1], None] * mo_a[:, None, vir_a]).reshape(b, nov_sub)
                    Ab = (mo_b[:, occ_b, None] * mo_b[:, None, vir_b]).reshape(b, nov_b)
                    lib.dot((Ai * fw[p0:p1, None]).T, Ab, alpha=1.0, c=acc, beta=1.0)
            mat_cp[i0:i1, :, :, :] = (mat_cp[i0:i1, :, :, :]
                                      + 2.0 * acc.reshape(i1 - i0, nvir_a, nocc_b, nvir_b))

    comm.Barrier()
    chkf.close()
    return 0

def mat_cp_add_fxc(filename, memlimit):
    mol = helper.load_mol_mpi(filename, comm)
    chkf = helper.open_h5(filename, 'a', comm=comm)
    occ_a = chkf['scf/occ_a'][()]
    vir_a = chkf['scf/vir_a'][()]
    nocc_a = len(occ_a)
    mocoef_a = chkf['scf/mocoef_a'][:, :]
    nmo = mocoef_a.shape[1]
    coords = chkf['scf/coords'][:, :]
    aoval_opt = chkf['scf/aoval'][:, :] if 'aoval' in chkf['scf'] else None
    weights = chkf['scf/weights'][:]
    fxc = chkf['scf/dfa_fxc'][...]
    if chkf['scf/wfntyp'][()] == b'U':
        occ_b = chkf['scf/occ_b'][()]
        nocc_b = len(occ_b)
        vir_b = chkf['scf/vir_b'][()]
        mocoef_b = chkf['scf/mocoef_b'][:, :]
    else:
        occ_b = None
        nocc_b = None
        vir_b = None
        mocoef_b = None
    chkf.close()

    if not np.any(fxc):
        comm.Barrier()
        return 0

    batch_max = max(1, int(np.sqrt(0.8 * memlimit * 1024 * 1024 / 8 / max(1, nmo * nmo) / 2)))

    def _batch(nocc):
        return max(1, min(batch_max, nocc))

    iprint(f"fxc batch_size = {_batch(nocc_a)} / {nocc_a}")

    if mocoef_b is not None and nocc_b is not None:
        if fxc.ndim == 5:
            fxc_aa, fxc_ab, fxc_bb = fxc[0, :, 0, :, :], fxc[0, :, 1, :, :], fxc[1, :, 1, :, :]
        else:
            fxc_aa, fxc_ab, fxc_bb = fxc[:, 0], fxc[:, 1], fxc[:, 2]
        add_fxc_aa(filename, mol, coords, aoval_opt, mocoef_a, fxc_aa, weights, occ_a, vir_a, _batch(nocc_a), memlimit, spin='aa')
        add_fxc_ab(filename, mol, coords, aoval_opt, mocoef_a, mocoef_b, fxc_ab, weights, occ_a, vir_a, occ_b, vir_b, _batch(nocc_a), memlimit)
        add_fxc_aa(filename, mol, coords, aoval_opt, mocoef_b, fxc_bb, weights, occ_b, vir_b, _batch(nocc_b), memlimit, spin='bb')
    else:
        add_fxc_aa(filename, mol, coords, aoval_opt, mocoef_a, fxc, weights, occ_a, vir_a, _batch(nocc_a), memlimit, spin='aa')

    return 0

def mat_orbs_add_fxc_aa(filename, mol, coords, aoval_opt, fxc, mocoef, occ, vir, weights, memlimit, spin='aa'):
    if spin not in ('aa', 'bb'):
        raise ValueError("spin must be 'aa' or 'bb'")

    chkf = helper.open_h5(filename, 'a', comm=comm)
    coef = 2.0 if 'fukui_ab' in chkf['mat'] else 4.0

    npts = coords.shape[0]
    nmo = mocoef.shape[1]
    nocc, nvir = len(occ), len(vir)
    nov = nocc * nvir
    is_gga = fxc.ndim == 3
    nvar = int(fxc.shape[0]) if is_gga else 1

    blk = max(64, min(2048, int(0.4 * memlimit * 1024**2 / max(8, 8 * nvar * max(nov, nmo))),
                      max(64, npts // max(1, 4 * size))))

    Wf = None if is_gga else (fxc * weights)
    buf_fia = np.zeros((nmo, nov), dtype=np.float64)
    buf_fg = np.zeros((nmo, nmo), dtype=np.float64)
    for k, p0 in enumerate(range(0, npts, blk)):
        if k % size != rank:
            continue
        p1 = min(p0 + blk, npts)
        b = p1 - p0
        if is_gga:
            ao_b = dft.numint.eval_ao(mol, coords[p0:p1], deriv=1)
            Xi_ov, Xi_diag = _mo_xi_ov_and_diag(ao_b, mocoef, occ, vir, nvar, need_ov=True, need_diag=True)
            wf_xy = fxc[:, :, p0:p1] * weights[None, None, p0:p1]
            W_diag_2d = _scale_xi_left(wf_xy, Xi_diag).reshape(nvar * b, nmo)
            if nov > 0:
                lib.dot(W_diag_2d.T, Xi_ov.reshape(nvar * b, nov), alpha=1.0, c=buf_fia, beta=1.0)
            lib.dot(W_diag_2d.T, Xi_diag.reshape(nvar * b, nmo), alpha=1.0, c=buf_fg, beta=1.0)
        else:
            ao_b = aoval_opt[p0:p1] if aoval_opt is not None else dft.numint.eval_ao(mol, coords[p0:p1], deriv=0)
            mo = lib.dot(ao_b, mocoef)
            F = mo * mo
            FW = F * Wf[p0:p1, None]
            pair = (mo[:, occ, None] * mo[:, None, vir]).reshape(b, nov)
            lib.dot(FW.T, pair, alpha=1.0, c=buf_fia, beta=1.0)
            lib.dot(FW.T, F, alpha=1.0, c=buf_fg, beta=1.0)
    tot_fia = np.empty_like(buf_fia); tot_fg = np.empty_like(buf_fg)
    comm.Allreduce(buf_fia, tot_fia, op=MPI.SUM)
    comm.Allreduce(buf_fg, tot_fg, op=MPI.SUM)

    mat_fukui = chkf[f'mat/fukui_{spin}']
    mat_eta = chkf[f'mat/eta_{spin}']
    mat_eta_4f = chkf[f'mat/eta_4f_{spin}']
    for f in range(rank, nmo, size):
        b_f = tot_fia[f].reshape(nocc, nvir)
        mat_fukui[f] = mat_fukui[f] + coef * b_f
        mat_eta[f] = mat_eta[f] + b_f
        mat_eta_4f[f, :] = mat_eta_4f[f, :] + tot_fg[f]

    comm.Barrier()
    chkf.close()
    return 0

def mat_orbs_add_fxc_ab(filename, mol, coords, aoval_opt, fxc, mocoef_a, mocoef_b, occ_a, vir_a, occ_b, vir_b, weights, memlimit, spin='ab'):
    if spin not in ('ab', 'ba'):
        raise ValueError("spin must be 'ab' or 'ba'")

    chkf = helper.open_h5(filename, 'a', comm=comm)
    if spin == 'ab':
        mocoef_f, mocoef_p, occ, vir = mocoef_a, mocoef_b, occ_b, vir_b
    else:
        mocoef_f, mocoef_p, occ, vir = mocoef_b, mocoef_a, occ_a, vir_a

    npts = coords.shape[0]
    nmo = mocoef_f.shape[1]
    nocc, nvir = len(occ), len(vir)
    nov = nocc * nvir
    is_gga = fxc.ndim == 3
    nvar = int(fxc.shape[0]) if is_gga else 1

    blk = max(64, min(2048, int(0.4 * memlimit * 1024**2 / max(8, 8 * nvar * max(nov, nmo))),
                      max(64, npts // max(1, 4 * size))))

    Wf = None if is_gga else (fxc * weights)
    buf_fia = np.zeros((nmo, nov), dtype=np.float64)
    buf_fg = np.zeros((nmo, nmo), dtype=np.float64)
    for k, p0 in enumerate(range(0, npts, blk)):
        if k % size != rank:
            continue
        p1 = min(p0 + blk, npts)
        b = p1 - p0
        if is_gga:
            ao_b = dft.numint.eval_ao(mol, coords[p0:p1], deriv=1)
            _, Xi_diag_f = _mo_xi_ov_and_diag(ao_b, mocoef_f, (), (), nvar, need_ov=False, need_diag=True)
            Xi_ov_p, Xi_diag_p = _mo_xi_ov_and_diag(ao_b, mocoef_p, occ, vir, nvar, need_ov=True, need_diag=True)
            wf_xy = fxc[:, :, p0:p1] * weights[None, None, p0:p1]
            W_diag_2d = _scale_xi_left(wf_xy, Xi_diag_f).reshape(nvar * b, nmo)
            if nov > 0:
                lib.dot(W_diag_2d.T, Xi_ov_p.reshape(nvar * b, nov), alpha=1.0, c=buf_fia, beta=1.0)
            lib.dot(W_diag_2d.T, Xi_diag_p.reshape(nvar * b, nmo), alpha=1.0, c=buf_fg, beta=1.0)
        else:
            ao_b = aoval_opt[p0:p1] if aoval_opt is not None else dft.numint.eval_ao(mol, coords[p0:p1], deriv=0)
            mf_ = lib.dot(ao_b, mocoef_f)
            mp_ = lib.dot(ao_b, mocoef_p)
            F = mf_ * mf_
            G = mp_ * mp_
            FW = F * Wf[p0:p1, None]
            pair = (mp_[:, occ, None] * mp_[:, None, vir]).reshape(b, nov)
            lib.dot(FW.T, pair, alpha=1.0, c=buf_fia, beta=1.0)
            lib.dot(FW.T, G, alpha=1.0, c=buf_fg, beta=1.0)
    tot_fia = np.empty_like(buf_fia); tot_fg = np.empty_like(buf_fg)
    comm.Allreduce(buf_fia, tot_fia, op=MPI.SUM)
    comm.Allreduce(buf_fg, tot_fg, op=MPI.SUM)

    mat_fukui = chkf[f'mat/fukui_{spin}']
    mat_eta = chkf[f'mat/eta_{spin}']
    mat_eta_4f = chkf[f'mat/eta_4f_{spin}']
    for f in range(rank, nmo, size):
        b_f = tot_fia[f].reshape(nocc, nvir)
        mat_fukui[f] = mat_fukui[f] + 2.0 * b_f
        mat_eta[f] = mat_eta[f] + b_f
        mat_eta_4f[f, :] = mat_eta_4f[f, :] + tot_fg[f]

    comm.Barrier()
    chkf.close()
    return 0

def mat_orbs_deg_avg(filename, nmo, degmo_a, degmo_b):
    # eta_4f row averaging [start:end, :] touches ALL columns and column
    # averaging [:, start:end] touches ALL rows, so rank 0 performs all
    # averaging via serial HDF5 (avoids uncached mpio column-slice traffic).
    comm.Barrier()

    def _run_rank0():
        with h5py.File(filename, 'a') as chkf:
            mat_fukui_aa = chkf['mat/fukui_aa']
            mat_eta_aa = chkf['mat/eta_aa']
            mat_eta_xx_aa = chkf['mat/eta_xx_aa']
            mat_eta_4f_aa = chkf['mat/eta_4f_aa']
            for i in range(nmo):
                deg = degmo_a[i]
                if deg >= 2:
                    count = int(deg) - 1
                    start = i
                    end = min(i + count + 1, nmo)
                    mat_fukui_aa[start:end] = np.mean(mat_fukui_aa[start:end], axis=0, keepdims=True)
                    mat_eta_aa[start:end] = np.mean(mat_eta_aa[start:end], axis=0, keepdims=True)
                    mat_eta_xx_aa[start:end] = np.mean(mat_eta_xx_aa[start:end], axis=0, keepdims=True)
                    mat_eta_4f_aa[start:end, :] = np.mean(mat_eta_4f_aa[start:end, :], axis=0, keepdims=True)
                    mat_eta_4f_aa[:, start:end] = np.mean(mat_eta_4f_aa[:, start:end], axis=1, keepdims=True)

            if degmo_b is not None:
                mat_fukui_ab = chkf['mat/fukui_ab']
                mat_eta_ab = chkf['mat/eta_ab']
                mat_fukui_ba = chkf['mat/fukui_ba']
                mat_eta_ba = chkf['mat/eta_ba']
                mat_fukui_bb = chkf['mat/fukui_bb']
                mat_eta_bb = chkf['mat/eta_bb']
                mat_eta_xx_bb = chkf['mat/eta_xx_bb']
                mat_eta_4f_ab = chkf['mat/eta_4f_ab']
                mat_eta_4f_ba = chkf['mat/eta_4f_ba']
                mat_eta_4f_bb = chkf['mat/eta_4f_bb']

                for i in range(nmo):
                    deg = degmo_a[i]
                    if deg >= 2:
                        count = int(deg) - 1
                        start = i
                        end = min(i + count + 1, nmo)
                        mat_fukui_ab[start:end] = np.mean(mat_fukui_ab[start:end], axis=0, keepdims=True)
                        mat_eta_ab[start:end] = np.mean(mat_eta_ab[start:end], axis=0, keepdims=True)
                        mat_eta_4f_ab[start:end, :] = np.mean(mat_eta_4f_ab[start:end, :], axis=0, keepdims=True)
                        mat_eta_4f_ba[:, start:end] = np.mean(mat_eta_4f_ba[:, start:end], axis=1, keepdims=True)

                for i in range(nmo):
                    deg = degmo_b[i]
                    if deg >= 2:
                        count = int(deg) - 1
                        start = i
                        end = min(i + count + 1, nmo)
                        mat_fukui_bb[start:end] = np.mean(mat_fukui_bb[start:end], axis=0, keepdims=True)
                        mat_eta_bb[start:end] = np.mean(mat_eta_bb[start:end], axis=0, keepdims=True)
                        mat_fukui_ba[start:end] = np.mean(mat_fukui_ba[start:end], axis=0, keepdims=True)
                        mat_eta_ba[start:end] = np.mean(mat_eta_ba[start:end], axis=0, keepdims=True)
                        mat_eta_xx_bb[start:end] = np.mean(mat_eta_xx_bb[start:end], axis=0, keepdims=True)
                        mat_eta_4f_ab[:, start:end] = np.mean(mat_eta_4f_ab[:, start:end], axis=1, keepdims=True)
                        mat_eta_4f_ba[start:end, :] = np.mean(mat_eta_4f_ba[start:end, :], axis=0, keepdims=True)
                        mat_eta_4f_bb[start:end, :] = np.mean(mat_eta_4f_bb[start:end, :], axis=0, keepdims=True)
                        mat_eta_4f_bb[:, start:end] = np.mean(mat_eta_4f_bb[:, start:end], axis=1, keepdims=True)
        return 0

    helper.run_on_rank0(comm, _run_rank0, bcast_result=False)
    return 0

def mat_orbs(filename, memlimit):
    mol = helper.load_mol_mpi(filename, comm)
    with h5py.File(filename, 'r') as chkf:
        alpha = chkf['scf/dfa_xx'][()]
        coords = chkf['scf/coords'][:, :]
        aoval_opt = chkf['scf/aoval'][:, :] if 'aoval' in chkf['scf'] else None
        weights = chkf['scf/weights'][:]
        nmo = int(chkf['scf/nmo'][()])
        occ_a = chkf['scf/occ_a'][()]
        vir_a = chkf['scf/vir_a'][()]
        mocoef_a = chkf['scf/mocoef_a'][:, :]
        degmo_a = chkf['scf/degmo_a'][:]
        fxc = chkf['scf/dfa_fxc'][...]
        if chkf['scf/wfntyp'][()] == b'U':
            occ_b = chkf['scf/occ_b'][()]
            vir_b = chkf['scf/vir_b'][()]
            mocoef_b = chkf['scf/mocoef_b'][:, :]
            degmo_b = chkf['scf/degmo_b'][:]
        else:
            occ_b = None
            vir_b = None
            mocoef_b = None
            degmo_b = None
        coef = 2 if 'pqrs_ab' in chkf['mat'] else 4
    comm.Barrier()

    rdcc = min(512 * 1024**2, max(64 * 1024**2, 2 * nmo * nmo * nmo * 8))

    def _fill_same_spin(spin, occ, vir, c_j):
        my_orbs = [i for i in range(nmo) if i % size == rank]
        orb_bytes = max(1, (2 * len(occ) * len(vir) + nmo * nmo + nmo) * 8)
        max_orbs = max(1, int(0.35 * memlimit * 1024**2 // orb_bytes))
        nsteps = comm.allreduce((len(my_orbs) + max_orbs - 1) // max_orbs, op=MPI.MAX)
        for step in range(max(1, nsteps)):
            sub = my_orbs[step * max_orbs:(step + 1) * max_orbs]
            buf = []
            if sub:
                with h5py.File(filename, 'r', rdcc_nbytes=rdcc, rdcc_nslots=100003, rdcc_w0=0.0) as fr:
                    pqrs = fr[f'mat/pqrs_{spin}']
                    for i in sub:
                        s_ii, s_ix = pqrs_diag_slices(pqrs, i, nmo)
                        ov_ii = s_ii[occ[:, None], vir]
                        ov_ix = s_ix[occ[:, None], vir]
                        buf.append((i, c_j * ov_ii - 2 * alpha * ov_ix, ov_ii, s_ix, np.diagonal(s_ii).copy()))
            comm.Barrier()
            with helper.open_h5(filename, 'a', comm=comm) as fw:
                mat_fukui = fw[f'mat/fukui_{spin}']
                mat_eta = fw[f'mat/eta_{spin}']
                mat_eta_xx = fw[f'mat/eta_xx_{spin}']
                mat_eta_4f = fw[f'mat/eta_4f_{spin}']
                for i, fk_i, et_i, xx_i, d_i in buf:
                    mat_fukui[i] = fk_i
                    mat_eta[i] = et_i
                    mat_eta_xx[i] = xx_i
                    mat_eta_4f[i, :] = d_i
            comm.Barrier()

    # aa: (fa,fa|ia,aa) (fa,fa|ga,ga)
    t0_sub = time.time()
    _fill_same_spin('aa', occ_a, vir_a, coef)
    tprint('  mat_orbs: aa main loop', t0_sub)
    t0_sub = time.time()

    if occ_b is not None and vir_b is not None:
        # ab: (fa,fa|ib,ab) (fa,fa|gb,gb)  AND  ba: (fb,fb|ia,aa) via the same
        # rows of pqrs_ab, read with HDF5 chunk caching and written row-aligned.
        occ_a_pos = {int(p): idx for idx, p in enumerate(occ_a)}
        my_p = [p for p in range(nmo) if p % size == rank]
        buf_ab = []
        buf_ba = []
        loc_eta4f_ab = np.zeros((nmo, nmo), dtype=np.float64)
        if my_p:
            with h5py.File(filename, 'r', rdcc_nbytes=rdcc, rdcc_nslots=100003, rdcc_w0=0.0) as fr:
                pqrs_ab = fr['mat/pqrs_ab']
                for p in my_p:
                    need_D = p in occ_a_pos
                    s_pp, D = pqrs_ab_slices(pqrs_ab, p, nmo, need_D)
                    if need_D:
                        idx = occ_a_pos[p]
                        d_vir = D[vir_a].T.copy()
                        buf_ba.append((idx, 2 * d_vir, d_vir))
                    d_pp = np.diagonal(s_pp).copy()
                    ov_ab = s_pp[occ_b[:, None], vir_b]
                    buf_ab.append((p, 2 * ov_ab, ov_ab, d_pp))
                    loc_eta4f_ab[p, :] = d_pp
        tot_eta4f_ab = np.empty_like(loc_eta4f_ab)
        comm.Allreduce(loc_eta4f_ab, tot_eta4f_ab, op=MPI.SUM)
        with helper.open_h5(filename, 'a', comm=comm) as fw:
            mat_fukui_ab = fw['mat/fukui_ab']
            mat_eta_ab = fw['mat/eta_ab']
            mat_eta_4f_ab = fw['mat/eta_4f_ab']
            mat_fukui_ba = fw['mat/fukui_ba']
            mat_eta_ba = fw['mat/eta_ba']
            mat_eta_4f_ba = fw['mat/eta_4f_ba']
            for p, fk_p, et_p, d_pp in buf_ab:
                mat_fukui_ab[p] = fk_p
                mat_eta_ab[p] = et_p
                mat_eta_4f_ab[p, :] = d_pp
                mat_eta_4f_ba[p, :] = tot_eta4f_ab[:, p]
            for idx, fk_col, et_col in buf_ba:
                mat_fukui_ba[:, idx, :] = fk_col
                mat_eta_ba[:, idx, :] = et_col
        comm.Barrier()
        # bb: (fb,fb|ib,ab) (fb,fb|gb,gb)
        _fill_same_spin('bb', occ_b, vir_b, 2)

    comm.Barrier()
    tprint('  mat_orbs: ab/ba + bb main loops', t0_sub)

    comm.Barrier()   # main loops above wrote rows other ranks will read below

    # add fxc to orbital matrices
    if np.any(fxc):
        t0_sub = time.time()
        if mocoef_b is not None and occ_b is not None:
            if fxc.ndim == 5:
                fxc_aa, fxc_ab, fxc_ba, fxc_bb = (
                    fxc[0, :, 0, :, :], fxc[0, :, 1, :, :], fxc[1, :, 0, :, :], fxc[1, :, 1, :, :]
                )
            else:
                fxc_aa, fxc_ab, fxc_ba, fxc_bb = fxc[:, 0], fxc[:, 1], fxc[:, 1], fxc[:, 2]
            mat_orbs_add_fxc_aa(filename, mol, coords, aoval_opt, fxc_aa, mocoef_a, occ_a, vir_a, weights, memlimit, spin='aa')
            tprint('  mat_orbs: add_fxc aa', t0_sub); t0_sub = time.time()
            mat_orbs_add_fxc_ab(filename, mol, coords, aoval_opt, fxc_ab, mocoef_a, mocoef_b, occ_a, vir_a, occ_b, vir_b, weights, memlimit, spin='ab')
            tprint('  mat_orbs: add_fxc ab', t0_sub); t0_sub = time.time()
            mat_orbs_add_fxc_ab(filename, mol, coords, aoval_opt, fxc_ba, mocoef_a, mocoef_b, occ_a, vir_a, occ_b, vir_b, weights, memlimit, spin='ba')
            tprint('  mat_orbs: add_fxc ba', t0_sub); t0_sub = time.time()
            mat_orbs_add_fxc_aa(filename, mol, coords, aoval_opt, fxc_bb, mocoef_b, occ_b, vir_b, weights, memlimit, spin='bb')
            tprint('  mat_orbs: add_fxc bb', t0_sub)
        else:
            mat_orbs_add_fxc_aa(filename, mol, coords, aoval_opt, fxc, mocoef_a, occ_a, vir_a, weights, memlimit, spin='aa')
            tprint('  mat_orbs: add_fxc aa', t0_sub)
    comm.Barrier()
    # average the degeneracy 
    mat_orbs_deg_avg(filename, nmo, degmo_a, degmo_b)

    return 0

def cg_prec_pure(fp):
    nocc_a = len(fp['scf/occ_a'][()])
    nvir_a = len(fp['scf/vir_a'][()])
    mat_cp = fp['mat/cp_aa']

    # one row slab (= one HDF5 chunk) per occupied index on rank 0, then
    # broadcast the diagonal vector so all ranks avoid redundant NFS reads
    prec = np.empty((nocc_a * nvir_a), dtype=np.float64)
    if rank == 0:
        for i in range(nocc_a):
            prec[i * nvir_a:(i + 1) * nvir_a] = np.diagonal(mat_cp[i][:, i, :])
    comm.Bcast(prec, root=0)
    if np.any(np.abs(prec) < 1e-10):
        raise RuntimeError(
            f"CP matrix has {int(np.sum(np.abs(prec) < 1e-10))} (near-)zero "
            f"diagonal element(s), smallest |d| = {np.abs(prec).min():.3e}. "
            "The solve cannot be preconditioned; check for (quasi-)degenerate "
            "frontier orbitals.")
    # A negative diagonal entry proves M is indefinite: a positive-definite
    # matrix necessarily has a positive diagonal. (Not the converse -- M can be
    # indefinite with an all-positive diagonal.)
    indefinite = bool(np.any(prec < 0.0))
    # 1/|d|, not 1/d: MINRES needs a POSITIVE DEFINITE preconditioner, and an
    # indefinite M has negative diagonal entries. For SPD M the diagonal is
    # positive, so this is identical to 1/d there.
    prec = 1.0 / np.abs(prec)
    return prec, indefinite

def cg_prec_mix(fp):
    nocc_a = len(fp['scf/occ_a'][()])
    nvir_a = len(fp['scf/vir_a'][()])
    nocc_b = len(fp['scf/occ_b'][()])
    nvir_b = len(fp['scf/vir_b'][()])
    mat_cp_aa = fp['mat/cp_aa']
    mat_cp_bb = fp['mat/cp_bb']

    # row slabs on rank 0, then broadcast (see cg_prec_pure)
    prec = np.empty((nocc_a * nvir_a + nocc_b * nvir_b), dtype=np.float64)
    if rank == 0:
        for i in range(nocc_a):
            prec[i * nvir_a:(i + 1) * nvir_a] = np.diagonal(mat_cp_aa[i][:, i, :])
        off = nocc_a * nvir_a
        for i in range(nocc_b):
            prec[off + i * nvir_b:off + (i + 1) * nvir_b] = np.diagonal(mat_cp_bb[i][:, i, :])
    comm.Bcast(prec, root=0)
    if np.any(np.abs(prec) < 1e-10):
        raise RuntimeError(
            f"CP matrix has {int(np.sum(np.abs(prec) < 1e-10))} (near-)zero "
            f"diagonal element(s), smallest |d| = {np.abs(prec).min():.3e}. "
            "The solve cannot be preconditioned; check for (quasi-)degenerate "
            "frontier orbitals.")
    # A negative diagonal entry proves M is indefinite: a positive-definite
    # matrix necessarily has a positive diagonal. (Not the converse -- M can be
    # indefinite with an all-positive diagonal.)
    indefinite = bool(np.any(prec < 0.0))
    # 1/|d|, not 1/d: MINRES needs a POSITIVE DEFINITE preconditioner, and an
    # indefinite M has negative diagonal entries. For SPD M the diagonal is
    # positive, so this is identical to 1/d there.
    prec = 1.0 / np.abs(prec)
    return prec, indefinite

def _bcast_cp_block(dset, shape):
    arr = np.empty(shape, dtype=np.float64)
    if rank == 0:
        arr[...] = dset[...].reshape(shape)
    comm.Bcast(arr, root=0)
    return arr

def _make_matvec_pure(mat_cp, nocc, nvir, memlimit):
    nov = nocc * nvir
    if nov * nov * 8 / 1024**2 <= 0.7 * memlimit:
        M_mem = _bcast_cp_block(mat_cp, (nov, nov))
        def matvec(x_1d):
            return M_mem @ x_1d
        return matvec
    def matvec(x_1d):
        # one row slab per occupied index (= one HDF5 chunk) + dgemv; a
        # per-(i,a) read would decompress each chunk nvir times per matvec
        y_2d = np.empty((nocc, nvir))
        for i in range(nocc):
            y_2d[i] = mat_cp[i].reshape(nvir, nov) @ x_1d
        return y_2d.ravel()
    return matvec

def _make_matvec_mix(mat_cp_aa, mat_cp_ab, mat_cp_bb, nocc_a, nvir_a, nocc_b, nvir_b, memlimit):
    nov_a = nocc_a * nvir_a
    nov_b = nocc_b * nvir_b
    need_mb = (nov_a * nov_a + nov_a * nov_b + nov_b * nov_b) * 8 / 1024**2
    if need_mb <= 0.7 * memlimit:
        Maa = _bcast_cp_block(mat_cp_aa, (nov_a, nov_a))
        Mab = _bcast_cp_block(mat_cp_ab, (nov_a, nov_b))
        Mbb = _bcast_cp_block(mat_cp_bb, (nov_b, nov_b))
        def matvec(x_1d):
            xa = x_1d[:nov_a]
            xb = x_1d[nov_a:]
            ya = Maa @ xa + Mab @ xb
            yb = Mab.T @ xa + Mbb @ xb
            return np.concatenate((ya, yb))
        return matvec
    def matvec(x_1d):
        x_2d_a = x_1d[:nov_a].reshape(nocc_a, nvir_a)
        x_2d_b = x_1d[nov_a:].reshape(nocc_b, nvir_b)
        y_2d_a = np.zeros_like(x_2d_a)
        y_2d_b = np.zeros_like(x_2d_b)
        xa_f = x_2d_a.ravel()
        xb_f = x_2d_b.ravel()
        for i in range(nocc_a):
            y_2d_a[i] = mat_cp_aa[i].reshape(nvir_a, nov_a) @ xa_f
            Bi = mat_cp_ab[i].reshape(nvir_a, nov_b)
            y_2d_a[i] += Bi @ xb_f
            y_2d_b += (Bi.T @ x_2d_a[i]).reshape(nocc_b, nvir_b)
        for i in range(nocc_b):
            y_2d_b[i] += mat_cp_bb[i].reshape(nvir_b, nov_b) @ xb_f
        return np.concatenate((y_2d_a.ravel(), y_2d_b.ravel()))
    return matvec

def mat_u_mk_pure(filename, memlimit=800, solver='auto'):
    chkf = helper.open_h5(filename, 'a', comm=comm)

    mat_cp = chkf['mat/cp_aa']
    mat_fukui = chkf['mat/fukui_aa']
    nmo, nocc, nvir = mat_fukui.shape
    mat_u_mk_aa = chkf['mat/u_mk_aa']

    # direct path: factorize M once, back-substitute all RHS of this rank
    solve, nov, _, info = cp_direct_solver(chkf, memlimit, openshell=False, solver=solver)
    if solve is not None:
        iprint(f"MU=K closed shell: direct solve ({info})")
        idx = [i for i in range(nmo) if i % size == rank]
        def get_rhs(i):
            return mat_fukui[i].astype(np.float64).ravel()
        def put_sol(i, x):
            mat_u_mk_aa[i] = x.reshape(nocc, nvir)
        solve_rhs_batched(solve, get_rhs, put_sol, idx, nov, memlimit)
        comm.Barrier()
        chkf.close()
        return 0
    iprint(f"MU=K closed shell: iterative CG fallback ({info})")

    prec, indefinite = cg_prec_pure(chkf)
    report_definiteness(indefinite)

    def apply_prec(v):
        return prec * v

    prec_op = LinearOperator((nocc * nvir, nocc * nvir), matvec=apply_prec, dtype=np.float64)

    # define conjugate gradient method
    matvec_mk_pure = _make_matvec_pure(mat_cp, nocc, nvir, memlimit)

    op = LinearOperator((nocc * nvir, nocc * nvir), matvec=matvec_mk_pure, dtype=np.float64)

    STATS.reset()
    iprint("solving MU=K CP-SCF equations (closed shell)")
    comm.Barrier()

    nfail = 0
    for i in range(nmo):
        if i % size != rank:
            continue
        if (i + 1) % 10 == 0 or i + 1 == nmo:
            print(f"    rank {rank}: orbital {i+1} / {nmo}", flush=True)
        rhs = mat_fukui[i].astype(np.float64).ravel()

        sol, info = run_krylov(op, rhs, prec_op, indefinite)

        if info > 0:
            nfail += 1
            print(f"    [!] Rank {rank}: Orbital {i+1} CG not converged after {info} iter")
        if info < 0:
            nfail += 1
            print(f"    [!] Rank {rank}: Orbital {i+1} CG failed (info={info})")

        mat_u_mk_aa[i] = sol.reshape(nocc, nvir)

    STATS.report('krylov')
    nfail = comm.allreduce(nfail)
    comm.Barrier()
    chkf.close()
    if nfail > 0:
        raise RuntimeError(f"MU=K (closed shell): {nfail} CG solve(s) did not "
                           "converge to the required true residual. Check the "
                           "'worst true residual' in the stats line above: if it is "
                           "close to the target the tolerance is the issue, if the "
                           "iteration count is at maxiter the conditioning is.")
    return 0

def mat_u_mk_mix(filename, memlimit=800, solver='auto'):
    chkf = helper.open_h5(filename, 'a', comm=comm)
    mat_cp_aa = chkf['mat/cp_aa']
    mat_cp_ab = chkf['mat/cp_ab']
    mat_cp_bb = chkf['mat/cp_bb']
    mat_fukui_aa = chkf['mat/fukui_aa']
    mat_fukui_ab = chkf['mat/fukui_ab']
    mat_fukui_ba = chkf['mat/fukui_ba']
    mat_fukui_bb = chkf['mat/fukui_bb']
    nmo, nocc_a, nvir_a = mat_fukui_aa.shape
    nmo, nocc_b, nvir_b = mat_fukui_bb.shape
    # first iter-solver
    mat_u_mk_aa = chkf['mat/u_mk_aa']
    mat_u_mk_ab = chkf['mat/u_mk_ab']
    # second iter-solver
    mat_u_mk_ba = chkf['mat/u_mk_ba']
    mat_u_mk_bb = chkf['mat/u_mk_bb']

    # direct path: factorize the spin-block M once; the two RHS families
    # (alpha-driven and beta-driven) share the same factorization.
    solve, nov_a, nov_b, info = cp_direct_solver(chkf, memlimit, openshell=True, solver=solver)
    if solve is not None:
        iprint(f"MU=K open shell: direct solve ({info})")
        nov = nov_a + nov_b
        idx = [i for i in range(nmo) if i % size == rank]
        def get_rhs1(i):
            return np.concatenate((mat_fukui_aa[i].astype(np.float64).ravel(),
                                   mat_fukui_ab[i].astype(np.float64).ravel()))
        def put_sol1(i, x):
            mat_u_mk_aa[i] = x[:nov_a].reshape(nocc_a, nvir_a)
            mat_u_mk_ab[i] = x[nov_a:].reshape(nocc_b, nvir_b)
        def get_rhs2(i):
            return np.concatenate((mat_fukui_ba[i].astype(np.float64).ravel(),
                                   mat_fukui_bb[i].astype(np.float64).ravel()))
        def put_sol2(i, x):
            mat_u_mk_ba[i] = x[:nov_a].reshape(nocc_a, nvir_a)
            mat_u_mk_bb[i] = x[nov_a:].reshape(nocc_b, nvir_b)
        solve_rhs_batched(solve, get_rhs1, put_sol1, idx, nov, memlimit)
        solve_rhs_batched(solve, get_rhs2, put_sol2, idx, nov, memlimit)
        comm.Barrier()
        chkf.close()
        return 0
    iprint(f"MU=K open shell: iterative CG fallback ({info})")

    prec, indefinite = cg_prec_mix(chkf)
    report_definiteness(indefinite)

    def apply_prec(v):
        return prec * v
    
    prec_op = LinearOperator((nocc_a * nvir_a + nocc_b * nvir_b, nocc_a * nvir_a + nocc_b * nvir_b), matvec=apply_prec, dtype=np.float64)

    # define conjugate gradient method
    matvec_mk_mix = _make_matvec_mix(mat_cp_aa, mat_cp_ab, mat_cp_bb,
                                     nocc_a, nvir_a, nocc_b, nvir_b, memlimit)

    op = LinearOperator((nocc_a * nvir_a + nocc_b * nvir_b, nocc_a * nvir_a + nocc_b * nvir_b), matvec=matvec_mk_mix, dtype=np.float64)

    STATS.reset()
    iprint("solving MU=K CP-SCF equations (open shell)")
    comm.Barrier()

    nfail = 0
    for i in range(nmo):
        if i % size != rank:
            continue
        if (i + 1) % 10 == 0 or i + 1 == nmo:
            print(f"    rank {rank}: orbital {i+1} / {nmo}", flush=True)
        rhs1_a = mat_fukui_aa[i].astype(np.float64)
        rhs1_b = mat_fukui_ab[i].astype(np.float64)
        rhs1 = np.concatenate((rhs1_a.ravel(), rhs1_b.ravel()))
        rhs2_a = mat_fukui_ba[i].astype(np.float64)
        rhs2_b = mat_fukui_bb[i].astype(np.float64)
        rhs2 = np.concatenate((rhs2_a.ravel(), rhs2_b.ravel()))

        sol1, info1 = run_krylov(op, rhs1, prec_op, indefinite)
        sol2, info2 = run_krylov(op, rhs2, prec_op, indefinite)

        if info1 > 0:
            nfail += 1
            print(f"    [!] Rank {rank}: Orbital {i+1} CG not converged for alpha spin after {info1} iter")
        if info2 > 0:
            nfail += 1
            print(f"    [!] Rank {rank}: Orbital {i+1} CG not converged for beta spin after {info2} iter")
        if info1 < 0:
            nfail += 1
            print(f"    [!] Rank {rank}: Orbital {i+1} CG failed for alpha spin (info={info1})")
        if info2 < 0:
            nfail += 1
            print(f"    [!] Rank {rank}: Orbital {i+1} CG failed for beta spin (info={info2})")

        mat_u_mk_aa[i] = sol1[:nocc_a * nvir_a].reshape(nocc_a, nvir_a)
        mat_u_mk_ab[i] = sol1[nocc_a * nvir_a:].reshape(nocc_b, nvir_b)
        mat_u_mk_ba[i] = sol2[:nocc_a * nvir_a].reshape(nocc_a, nvir_a)
        mat_u_mk_bb[i] = sol2[nocc_a * nvir_a:].reshape(nocc_b, nvir_b)

    STATS.report('krylov')
    nfail = comm.allreduce(nfail)
    comm.Barrier()
    chkf.close()
    if nfail > 0:
        raise RuntimeError(f"MU=K (open shell): {nfail} CG solve(s) did not "
                           "converge to the required true residual. Check the "
                           "'worst true residual' in the stats line above: if it is "
                           "close to the target the tolerance is the issue, if the "
                           "iteration count is at maxiter the conditioning is.")
    return 0

def mat_u_ms_pure(filename, memlimit=800, solver='auto'):
    chkf = helper.open_h5(filename, 'a', comm=comm)
    mat_cp = chkf['mat/cp_aa']
    aom = chkf['mat/aom_a']
    natm, nocc, nvir = aom.shape
    mat_u_ms_a = chkf['mat/u_ms_a']

    # direct path: factorize M once, back-substitute all RHS of this rank
    solve, nov, _, info = cp_direct_solver(chkf, memlimit, openshell=False, solver=solver)
    if solve is not None:
        iprint(f"MU=S closed shell: direct solve ({info})")
        idx = [i for i in range(natm) if i % size == rank]
        def get_rhs(i):
            return aom[i].astype(np.float64).ravel()
        def put_sol(i, x):
            mat_u_ms_a[i] = x.reshape(nocc, nvir)
        solve_rhs_batched(solve, get_rhs, put_sol, idx, nov, memlimit)
        comm.Barrier()
        chkf.close()
        return 0
    iprint(f"MU=S closed shell: iterative CG fallback ({info})")

    prec, indefinite = cg_prec_pure(chkf)
    report_definiteness(indefinite)

    def apply_prec(v):
        return prec * v
    
    prec_op = LinearOperator((nocc * nvir, nocc * nvir), matvec=apply_prec, dtype=np.float64)

    # define conjugate gradient method
    matvec_ms_pure = _make_matvec_pure(mat_cp, nocc, nvir, memlimit)

    op = LinearOperator((nocc * nvir, nocc * nvir), matvec=matvec_ms_pure, dtype=np.float64)

    STATS.reset()
    iprint("solving MU=S CP-SCF equations (closed shell)")
    comm.Barrier()

    nfail = 0
    for i in range(natm):
        if i % size != rank:
            continue
        print(f"    rank {rank}: atom {i+1} / {natm}", flush=True)
        rhs = aom[i].astype(np.float64).ravel()

        sol, info = run_krylov(op, rhs, prec_op, indefinite)

        if info > 0:
            nfail += 1
            print(f"    [!] Rank {rank}: Atom {i+1} CG not converged after {info} iter")
        if info < 0:
            nfail += 1
            print(f"    [!] Rank {rank}: Atom {i+1} CG failed (info={info})")

        mat_u_ms_a[i] = sol.reshape(nocc, nvir)
    STATS.report('krylov')
    nfail = comm.allreduce(nfail)
    comm.Barrier()
    chkf.close()
    if nfail > 0:
        raise RuntimeError(f"MU=S (closed shell): {nfail} CG solve(s) did not "
                           "converge to the required true residual. Check the "
                           "'worst true residual' in the stats line above: if it is "
                           "close to the target the tolerance is the issue, if the "
                           "iteration count is at maxiter the conditioning is.")
    return 0

def mat_u_ms_mix(filename, memlimit=800, solver='auto'):
    chkf = helper.open_h5(filename, 'a', comm=comm)
    mat_cp_aa = chkf['mat/cp_aa']
    mat_cp_ab = chkf['mat/cp_ab']
    mat_cp_bb = chkf['mat/cp_bb']
    aom_a = chkf['mat/aom_a']
    aom_b = chkf['mat/aom_b']
    natm, nocc_a, nvir_a = aom_a.shape
    natm, nocc_b, nvir_b = aom_b.shape
    mat_u_ms_a = chkf['mat/u_ms_a']
    mat_u_ms_b = chkf['mat/u_ms_b']

    # direct path: factorize the spin-block M once, back-substitute all atoms
    solve, nov_a, nov_b, info = cp_direct_solver(chkf, memlimit, openshell=True, solver=solver)
    if solve is not None:
        iprint(f"MU=S open shell: direct solve ({info})")
        nov = nov_a + nov_b
        idx = [i for i in range(natm) if i % size == rank]
        def get_rhs(i):
            return np.concatenate((aom_a[i].astype(np.float64).ravel(),
                                   aom_b[i].astype(np.float64).ravel()))
        def put_sol(i, x):
            mat_u_ms_a[i] = x[:nov_a].reshape(nocc_a, nvir_a)
            mat_u_ms_b[i] = x[nov_a:].reshape(nocc_b, nvir_b)
        solve_rhs_batched(solve, get_rhs, put_sol, idx, nov, memlimit)
        comm.Barrier()
        chkf.close()
        return 0
    iprint(f"MU=S open shell: iterative CG fallback ({info})")

    prec, indefinite = cg_prec_mix(chkf)
    report_definiteness(indefinite)

    def apply_prec(v):
        return prec * v
    
    prec_op = LinearOperator((nocc_a * nvir_a + nocc_b * nvir_b, nocc_a * nvir_a + nocc_b * nvir_b), matvec=apply_prec, dtype=np.float64)

    # define conjugate gradient method
    matvec_ms_mix = _make_matvec_mix(mat_cp_aa, mat_cp_ab, mat_cp_bb,
                                     nocc_a, nvir_a, nocc_b, nvir_b, memlimit)

    op = LinearOperator((nocc_a * nvir_a + nocc_b * nvir_b, nocc_a * nvir_a + nocc_b * nvir_b), matvec=matvec_ms_mix, dtype=np.float64)

    STATS.reset()
    iprint("solving MU=S CP-SCF equations (open shell)")
    comm.Barrier()

    nfail = 0
    for i in range(natm):
        if i % size != rank:
            continue
        print(f"    rank {rank}: atom {i+1} / {natm}", flush=True)
        rhs_a = aom_a[i].astype(np.float64)
        rhs_b = aom_b[i].astype(np.float64)
        rhs = np.concatenate((rhs_a.ravel(), rhs_b.ravel()))

        sol, info = run_krylov(op, rhs, prec_op, indefinite)

        if info > 0:
            nfail += 1
            print(f"    [!] Rank {rank}: Atom {i+1} CG not converged after {info} iter")
        if info < 0:
            nfail += 1
            print(f"    [!] Rank {rank}: Atom {i+1} CG failed (info={info})")

        mat_u_ms_a[i] = sol[:nocc_a * nvir_a].reshape(nocc_a, nvir_a)
        mat_u_ms_b[i] = sol[nocc_a * nvir_a:].reshape(nocc_b, nvir_b)
    STATS.report('krylov')
    nfail = comm.allreduce(nfail)
    comm.Barrier()
    chkf.close()
    if nfail > 0:
        raise RuntimeError(f"MU=S (open shell): {nfail} CG solve(s) did not "
                           "converge to the required true residual. Check the "
                           "'worst true residual' in the stats line above: if it is "
                           "close to the target the tolerance is the issue, if the "
                           "iteration count is at maxiter the conditioning is.")

    return 0

def cub_u_ms_pure(filename, grids, memlimit=800, solver='auto'):
    _refresh_mpi()
    mol = helper.load_mol_mpi(filename, comm)
    chkf = helper.open_h5(filename, 'a', comm=comm)
    occ = chkf['scf/occ_a'][()]
    vir = chkf['scf/vir_a'][()]
    nocc, nvir = len(occ), len(vir)
    aoval = dft.numint.eval_ao(mol, grids)
    mocoef = chkf['scf/mocoef_a'][:, :]
    npts = aoval.shape[0]
    mat_cp = chkf['mat/cp_aa']
    if 'cub' in chkf:
        if 'u_ms_a' in chkf['cub']:
            del chkf['cub/u_ms_a']
    else:
        chkf.create_group('cub')

    cub_u_ms_a = chkf.create_dataset('cub/u_ms_a', shape=(npts, nocc, nvir), dtype=np.float64)

    # direct path: one factorization serves every grid point (the old code ran
    # a full CG solve per point, i.e. 10^5-10^6 solves per cube grid)
    solve, nov, _, info = cp_direct_solver(chkf, memlimit, openshell=False, solver=solver)
    if solve is not None:
        iprint(f"MU=S grid (closed shell): direct solve ({info})")
        # RHS built per point: a full (npts, nocc, nvir) array needs
        # npts*nov*8 bytes (0.5 GB for a 50^3 grid at nov=530) and would blow
        # past the memory budget the solver just checked
        moval = np.dot(aoval, mocoef)
        mo_o = np.ascontiguousarray(moval[:, occ])
        mo_v = np.ascontiguousarray(moval[:, vir])
        idx = [i for i in range(npts) if i % size == rank]
        def get_rhs(i):
            return np.outer(mo_o[i], mo_v[i]).ravel()
        def put_sol(i, x):
            cub_u_ms_a[i] = x.reshape(nocc, nvir)
        solve_rhs_batched(solve, get_rhs, put_sol, idx, nov, memlimit)
        comm.Barrier()
        chkf.close()
        return 0
    iprint(f"MU=S grid (closed shell): iterative CG fallback ({info})")

    prec, indefinite = cg_prec_pure(chkf)
    report_definiteness(indefinite)

    def apply_prec(v):
        return prec * v
    
    prec_op = LinearOperator((nocc * nvir, nocc * nvir), matvec=apply_prec, dtype=np.float64)

    # define conjugate gradient method
    matvec_ms_pure = _make_matvec_pure(mat_cp, nocc, nvir, memlimit)

    op = LinearOperator((nocc * nvir, nocc * nvir), matvec=matvec_ms_pure, dtype=np.float64)

    moval = np.dot(aoval, mocoef)
    mo_o = np.ascontiguousarray(moval[:, occ])
    mo_v = np.ascontiguousarray(moval[:, vir])

    STATS.reset()
    iprint("solving MU=S CP-SCF equations (closed shell)")
    comm.Barrier()

    nfail = 0
    for i in range(npts):
        if i % size != rank:
            continue
        # every 1000 points print progress
        if (i+1) % 1000 == 0 or i == npts -1:
            print(f"    rank {rank}: grid point {i+1} / {npts}", flush=True)

        rhs = np.outer(mo_o[i], mo_v[i]).ravel()

        sol, info = run_krylov(op, rhs, prec_op, indefinite)

        if info > 0:
            nfail += 1
            print(f"    [!] Rank {rank}: Grid point {i+1} CG not converged after {info} iter")
        if info < 0:
            nfail += 1
            print(f"    [!] Rank {rank}: Grid point {i+1} CG failed (info={info})")

        cub_u_ms_a[i] = sol.reshape(nocc, nvir)
    STATS.report('krylov')
    nfail = comm.allreduce(nfail)
    comm.Barrier()
    chkf.close()
    if nfail > 0:
        raise RuntimeError(f"MU=S grid solve (closed shell): {nfail} CG solve(s) "
                           "did not converge to the required true residual. Check the "
                           "'worst true residual' in the stats line above: if it is "
                           "close to the target the tolerance is the issue, if the "
                           "iteration count is at maxiter the conditioning is.")
    return 0

def cub_u_ms_mix(filename, grids, memlimit=800, solver='auto'):
    _refresh_mpi()
    mol = helper.load_mol_mpi(filename, comm)
    chkf = helper.open_h5(filename, 'a', comm=comm)
    mat_cp_aa = chkf['mat/cp_aa']
    mat_cp_ab = chkf['mat/cp_ab']
    mat_cp_bb = chkf['mat/cp_bb']
    occ_a = chkf['scf/occ_a'][()]
    vir_a = chkf['scf/vir_a'][()]
    occ_b = chkf['scf/occ_b'][()]
    vir_b = chkf['scf/vir_b'][()]
    nocc_a, nvir_a = len(occ_a), len(vir_a)
    nocc_b, nvir_b = len(occ_b), len(vir_b)
    aoval = dft.numint.eval_ao(mol, grids)
    mocoef_a = chkf['scf/mocoef_a'][:, :]
    mocoef_b = chkf['scf/mocoef_b'][:, :]
    npts = aoval.shape[0]
    if 'cub' in chkf:
        if 'u_ms_a' in chkf['cub']:
            del chkf['cub/u_ms_a']
        if 'u_ms_b' in chkf['cub']:
            del chkf['cub/u_ms_b']
    else:
        chkf.create_group('cub')
    cub_u_ms_a = chkf.create_dataset('cub/u_ms_a', shape=(npts, nocc_a, nvir_a), dtype=np.float64)
    cub_u_ms_b = chkf.create_dataset('cub/u_ms_b', shape=(npts, nocc_b, nvir_b), dtype=np.float64)

    # direct path: one factorization serves every grid point
    solve, nov_a, nov_b, info = cp_direct_solver(chkf, memlimit, openshell=True, solver=solver)
    if solve is not None:
        iprint(f"MU=S grid (open shell): direct solve ({info})")
        nov = nov_a + nov_b
        # RHS built per point (see cub_u_ms_pure)
        moval = np.dot(aoval, mocoef_a)
        mo_o_a = np.ascontiguousarray(moval[:, occ_a])
        mo_v_a = np.ascontiguousarray(moval[:, vir_a])
        moval = np.dot(aoval, mocoef_b)
        mo_o_b = np.ascontiguousarray(moval[:, occ_b])
        mo_v_b = np.ascontiguousarray(moval[:, vir_b])
        idx = [i for i in range(npts) if i % size == rank]
        def get_rhs(i):
            return np.concatenate((np.outer(mo_o_a[i], mo_v_a[i]).ravel(),
                                   np.outer(mo_o_b[i], mo_v_b[i]).ravel()))
        def put_sol(i, x):
            cub_u_ms_a[i] = x[:nov_a].reshape(nocc_a, nvir_a)
            cub_u_ms_b[i] = x[nov_a:].reshape(nocc_b, nvir_b)
        solve_rhs_batched(solve, get_rhs, put_sol, idx, nov, memlimit)
        comm.Barrier()
        chkf.close()
        return 0
    iprint(f"MU=S grid (open shell): iterative CG fallback ({info})")

    prec, indefinite = cg_prec_mix(chkf)
    report_definiteness(indefinite)

    def apply_prec(v):
        return prec * v
    
    prec_op = LinearOperator((nocc_a * nvir_a + nocc_b * nvir_b, nocc_a * nvir_a + nocc_b * nvir_b), matvec=apply_prec, dtype=np.float64)

    # define conjugate gradient method
    matvec_ms_mix = _make_matvec_mix(mat_cp_aa, mat_cp_ab, mat_cp_bb,
                                     nocc_a, nvir_a, nocc_b, nvir_b, memlimit)

    op = LinearOperator((nocc_a * nvir_a + nocc_b * nvir_b, nocc_a * nvir_a + nocc_b * nvir_b), matvec=matvec_ms_mix, dtype=np.float64)

    moval = np.dot(aoval, mocoef_a)
    mo_o_a = np.ascontiguousarray(moval[:, occ_a])
    mo_v_a = np.ascontiguousarray(moval[:, vir_a])
    moval = np.dot(aoval, mocoef_b)
    mo_o_b = np.ascontiguousarray(moval[:, occ_b])
    mo_v_b = np.ascontiguousarray(moval[:, vir_b])

    STATS.reset()
    iprint("solving MU=S CP-SCF equations (open shell)")
    comm.Barrier()

    nfail = 0
    for i in range(npts):
        if i % size != rank:
            continue
        # every 1000 points print progress
        if (i+1) % 1000 == 0 or i == npts -1:
            print(f"    rank {rank}: grid point {i+1} / {npts}", flush=True)
        rhs = np.concatenate((np.outer(mo_o_a[i], mo_v_a[i]).ravel(),
                              np.outer(mo_o_b[i], mo_v_b[i]).ravel()))

        sol, info = run_krylov(op, rhs, prec_op, indefinite)

        if info > 0:
            nfail += 1
            print(f"    [!] Rank {rank}: Grid point {i+1} CG not converged after {info} iter")
        if info < 0:
            nfail += 1
            print(f"    [!] Rank {rank}: Grid point {i+1} CG failed (info={info})")

        cub_u_ms_a[i] = sol[:nocc_a * nvir_a].reshape(nocc_a, nvir_a)
        cub_u_ms_b[i] = sol[nocc_a * nvir_a:].reshape(nocc_b, nvir_b)
    STATS.report('krylov')
    nfail = comm.allreduce(nfail)
    comm.Barrier()
    chkf.close()
    if nfail > 0:
        raise RuntimeError(f"MU=S grid solve (open shell): {nfail} CG solve(s) "
                           "did not converge to the required true residual. Check the "
                           "'worst true residual' in the stats line above: if it is "
                           "close to the target the tolerance is the issue, if the "
                           "iteration count is at maxiter the conditioning is.")

    return 0

def fukuimat(filename, degmo, occ, vir, spin):
    r'''
    Fukui matrix of the type: F_pp\sigma,ia\tau
    degmo: degeneracy of the occupied and virtual orbital of \sigma = \tau spin
    occ, vir: occupied and virtual orbital list of \tau spin
    spin: aa, ab, ba, bb
    '''
    chkf = helper.open_h5(filename, 'a', comm=comm)
    nmo = len(occ) + len(vir)
    arr = np.arange(nmo)
    mat_u = chkf[f'mat/u_mk_{spin}']
    # off-diagonal elements
    fmat = np.zeros((nmo, nmo, nmo))
    fmat[:, occ[:, None], vir] = -1 * 0.5 * mat_u[:]
    fmat += fmat.transpose(0,2,1)
    # diagonal elements: every rank builds the COMPLETE array (this part is
    # cheap, in-memory), so the dataset content is well-defined and identical
    # across ranks.
    if spin == 'aa' or spin == 'bb':
        fmat[arr, arr, arr] = 1
        # average diagonal elements over degenerate sets
        for i in range(nmo):
            deg = degmo[i]
            if deg >= 2:
                count = int(deg) - 1
                start = i
                end = min(i + count + 1, nmo)
                fmat[start:end, arr, arr] = np.mean(fmat[start:end, arr, arr], axis=0, keepdims=True)

    # all ranks hold the identical complete fmat; distribute the WRITE by rows
    # (chunk-aligned, disjoint -> correct AND parallel I/O)
    dset = chkf[f'mat/fmat_{spin}']
    for p in range(nmo):
        if p % size != rank:
            continue
        dset[p, :, :] = fmat[p]
    comm.Barrier()
    chkf.close()
    return 0

def mat_fmat(filename):
    chkf = helper.open_h5(filename, 'a', comm=comm)
    occ_a = chkf['scf/occ_a'][()]
    vir_a = chkf['scf/vir_a'][()]
    degmo_a = chkf['scf/degmo_a'][:]
    if chkf['scf/wfntyp'][()] == b'U':
        occ_b = chkf['scf/occ_b'][()]
        vir_b = chkf['scf/vir_b'][()]
        degmo_b = chkf['scf/degmo_b'][:]
    else:
        occ_b = None
        vir_b = None
        degmo_b = None
    chkf.close()

    fukuimat(filename, degmo_a, occ_a, vir_a, spin='aa')
    if occ_b is not None and vir_b is not None:
        fukuimat(filename, None, occ_b, vir_b, spin='ab')
        fukuimat(filename, None, occ_a, vir_a, spin='ba')
        fukuimat(filename, degmo_b, occ_b, vir_b, spin='bb')
    
    return 0

def mat_eri(filename, memlimit):

    mol = helper.load_mol_mpi(filename, comm)
    bset = mol.ao_loc
    block = int(0.8 * memlimit * 1024 * 1024 / 8 / bset[-1] / bset[-1])
    nshl = len(bset) - 1
    edges = np.array([(i, min(i + block, nshl)) for i in range(0, nshl, block)])
    shl_blocks = np.array([(i0, i1, j0, j1) for (i0, i1) in edges for (j0, j1) in edges], dtype=np.int32)

    chkf = helper.open_h5(filename, 'a', comm=comm)
    for idx, (i0, i1, j0, j1) in enumerate(shl_blocks):
        if idx % size == rank:
            istart, iend = bset[i0], bset[i1]
            jstart, jend = bset[j0], bset[j1]
            chkf[f'mat/eri'][istart:iend, jstart:jend, :, :] = mol.intor('int2e', shls_slice=(i0, i1, j0, j1, 0, nshl, 0, nshl))
        else:
            chkf[f'mat/eri']

    comm.Barrier()
    chkf.close()
    return 0

def cdmft_kernel(filename, memlimit, solver='auto', ao2mo_impl='pyscf'):
    '''
    Kernel to compute the coupled-perturbed, Fukui and Hardness matrices from CDMFT
    '''
    _refresh_mpi()
    with helper.open_h5(filename, 'a', comm=comm) as chkf:
        wfntyp = chkf['scf/wfntyp'][()] # b'R', b'U', b'RO'

    t0 = time.time()
    helper.run_on_rank0(
        comm,
        lambda: dataio.cdmft_create_raw_all(filename, need_eri_pqrs=(ao2mo_impl != 'pyscf')),
        bcast_result=False,
    )
    tprint('dataset creation', t0)

    # NOTE: pqrs is NEVER compressed -- nothing reads it after mat_orbs, and it
    # is deleted at the end of eval_acdft, so both the compression time and the
    # archival space would be wasted. Everything
    # that is retained (cp_*, orbital matrices, u_*, fmat, cdft) is still
    # compressed, cp_* being the large one worth storing.
    if ao2mo_impl == 'pyscf':
        # PySCF generates the AO integrals on the fly: mat/eri is not needed
        ao2mo_pyscf(filename)
    else:
        t0 = time.time()
        mat_eri(filename, memlimit)
        tprint('ERI computation (AO)', t0)
        t0 = time.time()
        ao2mo(filename, memlimit)
        tprint('AO to MO transformation', t0)

    t0 = time.time()
    mat_cp_add_jk(filename, memlimit)
    tprint('CP matrix: J/K assembly', t0)
    t0 = time.time()
    mat_cp_add_epsilon(filename)
    tprint('CP matrix: orbital-energy diagonal', t0)
    t0 = time.time()
    mat_cp_add_fxc(filename, memlimit)
    tprint('CP matrix: fxc quadrature', t0)
    # NOTE: cp_* is deliberately left UNCOMPRESSED until after the CP-SCF
    # solves below. Compressing it here would make every CG matrix-vector
    # product re-decompress the whole matrix.

    t0 = time.time()
    mat_orbs(filename, memlimit)
    tprint('orbital matrices (K^f, K^eta)', t0)
    t0 = time.time()
    helper.run_on_rank0(comm, lambda: dataio.mat_orbs_compress_gzip(filename), bcast_result=False)
    tprint('orbital matrices compression', t0)


    t0 = time.time()
    mat_aom(filename, memlimit)
    tprint('atomic overlap matrices (S^A)', t0)
    t0 = time.time()
    helper.run_on_rank0(comm, lambda: dataio.mat_aom_compress_gzip(filename), bcast_result=False)
    tprint('atomic overlap gzip compression', t0)

    t0 = time.time()
    if wfntyp == b'U':
        mat_u_ms_mix(filename, memlimit, solver)
    else:
        mat_u_ms_pure(filename, memlimit, solver)
    tprint('U matrices: MU=S solve', t0)
    t0 = time.time()
    if wfntyp == b'U':
        mat_u_mk_mix(filename, memlimit, solver)
    else:
        mat_u_mk_pure(filename, memlimit, solver)
    tprint('U matrices: MU=K solve', t0)
    t0 = time.time()
    helper.run_on_rank0(comm, lambda: dataio.mat_u_compress_gzip(filename), bcast_result=False)
    tprint('U matrices gzip compression', t0)

    # cp_* is compressed only now, i.e. after every solver has finished
    # reading it
    t0 = time.time()
    helper.run_on_rank0(comm, lambda: dataio.mat_cp_compress_gzip(filename), bcast_result=False)
    tprint('CP matrix gzip compression', t0)

    t0 = time.time()
    mat_fmat(filename)
    tprint('Fukui matrix construction', t0)
    t0 = time.time()
    helper.run_on_rank0(comm, lambda: dataio.fmat_compress_gzip(filename), bcast_result=False)
    tprint('Fukui matrix gzip compression', t0)

    # TO DO: mat_lrm(filename) # to be implemented

    comm.Barrier()

    return 0

def cdft_n0v2(fp, wfntyp):
    if wfntyp == b'R':
        uu = fp['mat/u_ms_a'][:]
        ss = fp['mat/aom_a'][:]
        ret_a = -4 * np.einsum('pij,qij->pq', uu, ss)
        ret_b = None
    elif wfntyp == b'U':
        uu = fp['mat/u_ms_a'][:]
        ss = fp['mat/aom_a'][:]
        ret_a = -2 * np.einsum('pij,qij->pq', uu, ss)
        uu = fp['mat/u_ms_b'][:]
        ss = fp['mat/aom_b'][:]
        ret_b = -2 * np.einsum('pij,qij->pq', uu, ss)
    elif wfntyp == b'RO':
        raise NotImplementedError('RO type wfn is not implemented yet!')
    else:
        raise TypeError('Unknown wfn type!')

    return ret_a, ret_b

def cdft_n1v1(fp, wfntyp):
    if wfntyp == b'R':
        # method 1: use u_ms
        # uu = fp['mat/u_ms_a'][:]
        # kk = fp['mat/fukui_aa'][:]
        # ss = fp['mat/ffaom_a'][:]
        # ret_a = ss - np.einsum('pij,kij->pk', uu, kk)

        # method 2: use u_mk
        uu = fp['mat/u_mk_aa'][:]
        ss = fp['mat/aom_a'][:]
        ff = fp['mat/ffaom_a'][:]
        ret_a = ff - np.einsum('pij,kij->kp', uu, ss)
        ret_b = None
    elif wfntyp == b'U':
        # # method 1: use u_ms
        # # alpha spin fukui
        # uu = fp['mat/u_ms_a'][:]
        # ss = fp['mat/ffaom_a'][:]
        # kk = fp['mat/fukui_aa'][:]
        # ret_a = ss - np.einsum('pij,kij->pk', uu, kk)
        # uu = fp['mat/u_ms_b'][:]
        # kk = fp['mat/fukui_ab'][:]
        # ret_a -= np.einsum('pij,kij->pk', uu, kk)
        # # beta spin fukui
        # uu = fp['mat/u_ms_b'][:]
        # ss = fp['mat/ffaom_b'][:]
        # kk = fp['mat/fukui_bb'][:]
        # ret_b = ss - np.einsum('pij,kij->pk', uu, kk)
        # uu = fp['mat/u_ms_a'][:]
        # kk = fp['mat/fukui_ba'][:]
        # ret_b -= np.einsum('pij,kij->pk', uu, kk)

        # method 2: use u_mk
        # alpha spin fukui
        ff = fp['mat/ffaom_a'][:]
        uu = fp['mat/u_mk_aa'][:]
        ss = fp['mat/aom_a'][:]
        ret_a = ff - np.einsum('pij,kij->kp', uu, ss)
        uu = fp['mat/u_mk_ab'][:]
        ss = fp['mat/aom_b'][:]
        ret_a -= np.einsum('pij,kij->kp', uu, ss)
        # beta spin fukui
        ff = fp['mat/ffaom_b'][:]
        uu = fp['mat/u_mk_bb'][:]
        ss = fp['mat/aom_b'][:]
        ret_b = ff - np.einsum('pij,kij->kp', uu, ss)
        uu = fp['mat/u_mk_ba'][:]
        ss = fp['mat/aom_a'][:]
        ret_b -= np.einsum('pij,kij->kp', uu, ss)

    elif wfntyp == b'RO':
        raise NotImplementedError('RO type wfn is not implemented yet!')
    else:
        raise TypeError('Unknown wfn type!')

    return ret_a, ret_b

def cdft_n2v0(fp, wfntyp):
    if wfntyp == b'R':
        f4 = fp['mat/eta_4f_aa'][:]
        uu = fp['mat/u_mk_aa'][:]
        fe = fp['mat/eta_aa'][:]
        ret_aa = f4 - np.einsum('pij,qij->pq', uu, fe)
        alpha = fp['scf/dfa_xx'][()]
        if alpha != 0:
            uu = fp['mat/fmat_aa'][:]
            fe = fp['mat/eta_xx_aa'][:]
            ret_aa -= 0.5 * alpha * np.einsum('pij,qij->pq', uu, fe)
        ret_ab = ret_ba = ret_bb = None
    elif wfntyp == b'U':
        # alpha-alpha spin hardness
        f4 = fp['mat/eta_4f_aa'][:]
        uu = fp['mat/u_mk_aa'][:]
        fe = fp['mat/eta_aa'][:]
        ret_aa = f4 - np.einsum('pij,qij->pq', uu, fe)
        uu = fp['mat/u_mk_ab'][:]
        fe = fp['mat/eta_ab'][:]
        ret_aa -= np.einsum('pij,qij->pq', uu, fe)
        # alpha-beta spin hardness
        f4 = fp['mat/eta_4f_ab'][:]
        uu = fp['mat/u_mk_aa'][:]
        fe = fp['mat/eta_ba'][:]
        ret_ab = f4 - np.einsum('pij,qij->pq', uu, fe)
        uu = fp['mat/u_mk_ab'][:]
        fe = fp['mat/eta_bb'][:]
        ret_ab -= np.einsum('pij,qij->pq', uu, fe)
        # beta-alpha spin hardness
        f4 = fp['mat/eta_4f_ba'][:]
        uu = fp['mat/u_mk_ba'][:]
        fe = fp['mat/eta_aa'][:]
        ret_ba = f4 - np.einsum('pij,qij->pq', uu, fe)
        uu = fp['mat/u_mk_bb'][:]
        fe = fp['mat/eta_ab'][:]
        ret_ba -= np.einsum('pij,qij->pq', uu, fe)
        # beta-beta spin hardness
        f4 = fp['mat/eta_4f_bb'][:]
        uu = fp['mat/u_mk_ba'][:]
        fe = fp['mat/eta_ba'][:]
        ret_bb = f4 - np.einsum('pij,qij->pq', uu, fe)
        uu = fp['mat/u_mk_bb'][:]
        fe = fp['mat/eta_bb'][:]
        ret_bb -= np.einsum('pij,qij->pq', uu, fe)
        alpha = fp['scf/dfa_xx'][()]
        if alpha != 0:
            # alpha-alpha spin
            uu = fp['mat/fmat_aa'][:]
            fe = fp['mat/eta_xx_aa'][:]
            ret_aa -= alpha * np.einsum('pij,qij->pq', uu, fe)
            # alpha-beta spin (beta density relaxation enters beta exchange)
            uu = fp['mat/fmat_ab'][:]
            fe = fp['mat/eta_xx_bb'][:]
            ret_ab -= alpha * np.einsum('pij,qij->pq', uu, fe)
            # beta-alpha spin (alpha density relaxation enters alpha exchange)
            uu = fp['mat/fmat_ba'][:]
            fe = fp['mat/eta_xx_aa'][:]
            ret_ba -= alpha * np.einsum('pij,qij->pq', uu, fe)
            # beta-beta spin
            uu = fp['mat/fmat_bb'][:]
            fe = fp['mat/eta_xx_bb'][:]
            ret_bb -= alpha * np.einsum('pij,qij->pq', uu, fe)

    elif wfntyp == b'RO':
        raise NotImplementedError('RO type wfn is not implemented yet!')
    else:
        raise TypeError('Unknown wfn type!')

    return ret_aa, ret_ab, ret_ba, ret_bb

def cdft_kernel(filename):
    '''
    Kernel function to evaluate CDFT response functions
    '''
    _refresh_mpi()
    t0 = time.time()

    def _run_rank0():
        dataio.cdft_create_compress(filename)
        with h5py.File(filename, 'a') as chkf:
            wfntyp = chkf['scf/wfntyp'][()]
            lrf_a, lrf_b = cdft_n0v2(chkf, wfntyp)
            ff_a, ff_b = cdft_n1v1(chkf, wfntyp)
            eta_aa, eta_ab, eta_ba, eta_bb = cdft_n2v0(chkf, wfntyp)
            chkf['cdft/lrf_a'][:, :] = lrf_a
            chkf['cdft/ff_a'][:, :] = ff_a
            chkf['cdft/eta_aa'][:, :] = eta_aa
            if wfntyp == b'U':
                chkf['cdft/lrf_b'][:, :] = lrf_b
                chkf['cdft/ff_b'][:, :] = ff_b
                chkf['cdft/eta_ab'][:, :] = eta_ab
                chkf['cdft/eta_ba'][:, :] = eta_ba
                chkf['cdft/eta_bb'][:, :] = eta_bb
        return 0

    helper.run_on_rank0(comm, _run_rank0, bcast_result=False)
    tprint('CDFT descriptor contraction', t0)

    return 0

def eval_acdft(filename, memlimit=800, compress=1, compress_filter='gzip',
               solver='auto', cleanup=True, repack=True, ao2mo_impl='pyscf',
               restart=False, krylov='auto'):
    '''
    Evaluate all CDFT/CDMFT matrices and descriptors.

    memlimit        : working memory per MPI rank, in MB.  NOTE: larger is not
                      automatically faster -- the ao2mo stage has an optimum
                      where redundant flops and memory bandwidth cross.
    compress        : gzip level 1-9 for the stored matrices (1 = fastest,
                      near-identical size on this data), or None to disable.
                      The four-index intermediates (eri, pqrs) are never
                      compressed: they are deleted at the end (see cleanup).
    compress_filter : 'gzip', 'lzf' (much faster, slightly larger), or None
    solver          : CP-SCF solver for the U matrices
                      'auto'   dense factorization if it fits memlimit,
                               otherwise preconditioned CG (default)
                      'direct' force the dense factorization
                      'cg'     force the iterative solver (testing/benchmarks)
    cleanup         : delete mat/eri and mat/pqrs_* when everything is done.
                      Nothing reads them after mat_orbs -- neither the CDFT
                      contraction nor the cube-grid functions.  Set False to
                      keep them for restarts or debugging.
    repack          : rewrite the checkpoint after cleanup so the freed space
                      is actually returned to the file system (HDF5 keeps it
                      as reusable holes otherwise).  Ignored if cleanup=False.
    ao2mo_impl      : 'pyscf'    PySCF outcore ao2mo -- 8-fold symmetry, C,
                                 AO integrals on the fly, no mat/eri at all
                                 (substantially faster than 'internal')
                      'internal' the blocked transformation in this module,
                                 MPI-parallel, kept for cross-checking
    krylov          : iterative method used whenever the direct path is not
                      taken (solver='cg', or dense M exceeding memlimit)
                      'auto'   CG, falling back to MINRES if it does not
                               converge -- M is indefinite for broken-symmetry
                               and DeltaSCF references, where CG has no
                               convergence guarantee (default)
                      'cg'     CG only
                      'minres' MINRES only
    restart         : False (default) start from scratch -- any previous
                                 mat/, cdft/ and cub/ groups are removed and
                                 the file is repacked, so eval_acdft can be
                                 re-run on a checkpoint that already holds
                                 results without regenerating it from the
                                 wavefunction (genh5)
                      True       continue from where a previous run stopped
                                 -- NOT IMPLEMENTED YET
    '''
    if restart:
        raise NotImplementedError(
            "restart=True is not implemented yet. Use restart=False (the "
            "default), which deletes the previous mat/, cdft/ and cub/ groups "
            "and recomputes everything from the scf/ group.")
    if ao2mo_impl not in ('pyscf', 'internal'):
        raise ValueError("ao2mo_impl must be 'pyscf' or 'internal'")
    if krylov not in ('auto', 'cg', 'minres'):
        raise ValueError("krylov must be 'auto', 'cg' or 'minres'")
    global KRYLOV
    KRYLOV = krylov
    if solver not in ('auto', 'direct', 'cg'):
        raise ValueError("solver must be 'auto', 'direct' or 'cg'")

    _refresh_mpi()
    comm.Barrier()
    t_total = time.time()

    dataio.set_compression(compress, None if compress is None else compress_filter)

    # start from a clean slate: without this, create_dataset would fail on a
    # checkpoint that already contains results
    t0 = time.time()
    helper.run_on_rank0(comm, lambda: dataio.reset_output(filename, repack=True), bcast_result=False)

    if rank == 0:
        print("Starting to compute CDMFT matrices...")
        if compress is None or compress_filter is None:
            iprint("storage compression disabled")
        else:
            iprint(f"storage compression: {compress_filter} level {compress}")
        iprint(f"CP-SCF solver: {solver}")
        iprint(f"AO to MO implementation: {ao2mo_impl}")
        if solver != 'direct':
            iprint(f"iterative method: {krylov}")
    comm.Barrier()
    tprint('reset previous output', t0)

    cdmft_kernel(filename, memlimit, solver, ao2mo_impl)

    cdft_kernel(filename)

    if cleanup:
        t0 = time.time()
        helper.run_on_rank0(
            comm,
            lambda: dataio.cleanup_intermediates(filename, repack=repack),
            bcast_result=False,
        )
        tprint('cleanup (delete eri/pqrs' + (' + repack)' if repack else ')'), t0)

    if rank == 0:
        print(f"  [time] {'TOTAL eval_acdft':<42s} {time.time() - t_total:9.2f} s", flush=True)
        print("Normal termination of CDFT evaluation.")

    return 0


