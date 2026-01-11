import time
import h5py
import numpy as np
from mpi4py import MPI
from pyscf import dft, lib
from utils import check_wfn_type, get_degeneracy, eval_fxc
from aim import get_aimweights

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

compress_level = 4

def wfn_info(filename, mf, dfa, part):

    wfntyp = check_wfn_type(mf)
    if wfntyp == 'R':
        moene_a = mf.mo_energy
        moene_b = None
        mocoef_a = mf.mo_coeff
        mocoef_b = None
        moocc_a = mf.mo_occ
        moocc_b = None
        nocc_a = np.count_nonzero(moocc_a == 2.0)
        nvir_a = np.count_nonzero(moocc_a == 0.0)
        nocc_b = nvir_b = None
        degocc_a, degvir_a = get_degeneracy(moene_a, nocc_a, nvir_a)
        degocc_b = degvir_b = None
        fxc = eval_fxc(mf, dfa[0], dfa[1], dfa[2], spin="unpolarized")
    elif wfntyp == 'U':
        moene_a, moene_b = mf.mo_energy
        mocoef_a, mocoef_b = mf.mo_coeff
        moocc_a, moocc_b = mf.mo_occ
        nocc_a = np.count_nonzero(moocc_a == 1.0)
        nvir_a = np.count_nonzero(moocc_a == 0.0)
        nocc_b = np.count_nonzero(moocc_b == 1.0)
        nvir_b = np.count_nonzero(moocc_b == 0.0)
        degocc_a, degvir_a = get_degeneracy(moene_a, nocc_a, nvir_a)
        degocc_b, degvir_b = get_degeneracy(moene_b, nocc_b, nvir_b)
        fxc = eval_fxc(mf, dfa[0], dfa[1], dfa[2], spin="polarized")
    elif wfntyp == 'RO':
        raise NotImplementedError("CDFT evaluation for RO wavefunction not implemented")
    else:
        raise TypeError("Unknown wavefunction type")
    coords = mf.grids.coords
    weights = mf.grids.weights
    aoval = dft.numint.eval_ao(mf.mol, coords)
    wgt = get_aimweights(mf, part)
    natom = mf.mol.natm
    nmo = nocc_a + nvir_a

    chkf = h5py.File(filename, "a")
    if 'scf' in chkf:
        del chkf['scf']
    if 'mat' in chkf:
        del chkf['mat']
    if 'cdft' in chkf:
        del chkf['cdft']
    chkf.create_group('scf')
    chkf.create_group('mat')
    chkf.create_group('cdft')
    str_dtype = h5py.string_dtype(encoding="utf-8", length=100)

    chkf.create_dataset("scf/wfntyp", data=wfntyp, dtype=str_dtype)
    chkf.create_dataset("scf/natom", data=natom, dtype=np.int32)
    chkf.create_dataset("scf/aoval", data=aoval, dtype=np.float64)
    chkf.create_dataset("scf/coords", data=coords, dtype=np.float64)
    chkf.create_dataset("scf/weights", data=weights, dtype=np.float64)
    chkf.create_dataset("scf/wgt", data=wgt, dtype=np.float64)
    chkf.create_dataset("scf/mocoef_a", data=mocoef_a, dtype=np.float64)
    chkf.create_dataset("scf/moene_a", data=moene_a, dtype=np.float64)
    chkf.create_dataset("scf/moocc_a", data=moocc_a, dtype=np.float64)
    chkf.create_dataset("scf/nocc_a", data=nocc_a, dtype=np.int32)
    chkf.create_dataset("scf/nvir_a", data=nvir_a, dtype=np.int32)
    chkf.create_dataset("scf/nmo", data=nmo, dtype=np.int32)
    chkf.create_dataset("scf/degocc_a", data=degocc_a, dtype=np.int32)
    chkf.create_dataset("scf/degvir_a", data=degvir_a, dtype=np.int32)
    chkf.create_dataset("scf/dfa_xc", data=dfa[0] if dfa[1] is None else dfa[:2], dtype=str_dtype)
    chkf.create_dataset("scf/dfa_type", data=dfa[2], dtype=str_dtype)
    chkf.create_dataset("scf/dfa_xx", data=dfa[3], dtype=np.float64)
    chkf.create_dataset("scf/dfa_fxc", data=fxc, dtype=np.float64) # LDA
    
    if nocc_b is not None and nvir_b is not None:
        chkf.create_dataset("scf/mocoef_b", data=mocoef_b, dtype=np.float64)
        chkf.create_dataset("scf/moene_b", data=moene_b, dtype=np.float64)
        chkf.create_dataset("scf/moocc_b", data=moocc_b, dtype=np.float64)
        chkf.create_dataset("scf/nocc_b", data=nocc_b, dtype=np.int32)
        chkf.create_dataset("scf/nvir_b", data=nvir_b, dtype=np.int32)
        chkf.create_dataset("scf/degocc_b", data=degocc_b, dtype=np.int32)
        chkf.create_dataset("scf/degvir_b", data=degvir_b, dtype=np.int32)

    chkf.close()
    return 0

def eri_create_raw(filename, shl_blocks, bset, mpi=True):
    t0 = time.time()

    if mpi == True:
        chkf = h5py.File(filename, 'a', driver='mpio', comm=comm)
    else:
        chkf = h5py.File(filename, 'a')

    for idx, (i0, j0) in enumerate(shl_blocks):
        istart, iend = bset[i0], bset[i0+1]
        jstart, jend = bset[j0], bset[j0+1]
        chkf.create_dataset(f"mat/eri_{idx}", shape=(iend-istart, jend-jstart, bset[-1], bset[-1]), dtype=np.float64, chunks=(iend-istart, jend-jstart, bset[-1], bset[-1]))
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"ERI dataset creation time: {t1 - t0:.2f} seconds")
    return 0

def eri_compress_gzip(filename, shl_blocks, bset, mpi=False):
    t0 = time.time()
    assert mpi == False
    chkf = h5py.File(filename, 'a')
    nmo = chkf['scf/nmo'][()]
    eri_gzip = chkf.create_dataset("mat/eri", shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo, nmo), compression="gzip", compression_opts=compress_level) 
    
    for idx, (i0, j0) in enumerate(shl_blocks):
        istart, iend = bset[i0], bset[i0+1]
        jstart, jend = bset[j0], bset[j0+1]
        eri = chkf[f"mat/eri_{idx}"]
        eri_gzip[istart:iend, jstart:jend, :, :] = eri[:, :, :, :]
        del chkf[f"mat/eri_{idx}"]
        chkf.flush()

    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"ERI dataset compression time: {t1 - t0:.2f} seconds")
    return 0

def pqrs_create_raw(filename, mpi=True):
    t0 = time.time()
    if mpi == True:
        chkf = h5py.File(filename, 'a', driver='mpio', comm=comm)
    else:
        chkf = h5py.File(filename, 'a')
    nmo = chkf['scf/nmo'][()]
    chkf.create_dataset("mat/pqrs_aa", shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo, nmo))
    if chkf['scf/wfntyp'][()] == b'U':
        chkf.create_dataset("mat/pqrs_ab", shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo, nmo))
        chkf.create_dataset("mat/pqrs_bb", shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo, nmo))
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"pqrs dataset creation time: {t1 - t0:.2f} seconds")
    return 0

def pqrs_compress_gzip(filename, mpi=False):
    t0 = time.time()
    assert mpi == False
    chkf = h5py.File(filename, 'a')  
    nmo = chkf['scf/nmo'][()]
    pqrs_aa_gzip = chkf.create_dataset('mat/pqrs_aa_gzip', shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo, nmo), compression="gzip", compression_opts=compress_level)
    for i in range(nmo):
        pqrs_aa_gzip[i, :, :, :] = chkf['mat/pqrs_aa'][i, :, :, :]
    del chkf['mat/pqrs_aa']
    chkf.move('mat/pqrs_aa_gzip', 'mat/pqrs_aa')
    if chkf['scf/wfntyp'][()] == b'U':
        pqrs_ab_gzip = chkf.create_dataset('mat/pqrs_ab_gzip', shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo, nmo), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            pqrs_ab_gzip[i, :, :, :] = chkf['mat/pqrs_ab'][i, :, :, :]
        del chkf['mat/pqrs_ab']
        chkf.move('mat/pqrs_ab_gzip', 'mat/pqrs_ab')
        pqrs_bb_gzip = chkf.create_dataset('mat/pqrs_bb_gzip', shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo, nmo), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            pqrs_bb_gzip[i, :, :, :] = chkf['mat/pqrs_bb'][i, :, :, :]
        del chkf['mat/pqrs_bb']
        chkf.move('mat/pqrs_bb_gzip', 'mat/pqrs_bb')
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"pqrs dataset compression time: {t1 - t0:.2f} seconds")
    return 0

def mat_cp_create_raw(filename, mpi=True):
    t0 = time.time()
    if mpi == True:
        chkf = h5py.File(filename, 'a', driver='mpio', comm=comm)
    else:
        chkf = h5py.File(filename, 'a')
    nocc_a = chkf['scf/nocc_a'][()]
    nvir_a = chkf['scf/nvir_a'][()]
    chkf.create_dataset("mat/cp_aa", shape=(nocc_a, nvir_a, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nvir_a, nocc_a, nvir_a))
    if chkf['scf/wfntyp'][()] == b'U':
        nocc_b = chkf['scf/nocc_b'][()]
        nvir_b = chkf['scf/nvir_b'][()]
        chkf.create_dataset("mat/cp_ab", shape=(nocc_a, nvir_a, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nvir_a, nocc_b, nvir_b))
        chkf.create_dataset("mat/cp_bb", shape=(nocc_b, nvir_b, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nvir_b, nocc_b, nvir_b))
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"mat_cp dataset creation time: {t1 - t0:.2f} seconds")
    return 0

def mat_cp_compress_gzip(filename, mpi=False):
    t0 = time.time()
    assert mpi == False
    chkf = h5py.File(filename, 'a')  
    nocc_a = chkf['scf/nocc_a'][()]
    nvir_a = chkf['scf/nvir_a'][()]
    mat_cp_aa_gzip = chkf.create_dataset('mat/cp_aa_gzip', shape=(nocc_a, nvir_a, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nvir_a, nocc_a, nvir_a), compression="gzip", compression_opts=compress_level)
    for i in range(nocc_a):
        mat_cp_aa_gzip[i, :, :, :] = chkf['mat/cp_aa'][i, :, :, :]
    del chkf['mat/cp_aa']
    chkf.move('mat/cp_aa_gzip', 'mat/cp_aa')
    if chkf['scf/wfntyp'][()] == b'U':
        nocc_b = chkf['scf/nocc_b'][()]
        nvir_b = chkf['scf/nvir_b'][()]
        mat_cp_ab_gzip = chkf.create_dataset('mat/cp_ab_gzip', shape=(nocc_a, nvir_a, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nvir_a, nocc_b, nvir_b), compression="gzip", compression_opts=compress_level)
        for i in range(nocc_a):
            mat_cp_ab_gzip[i, :, :, :] = chkf['mat/cp_ab'][i, :, :, :]
        del chkf['mat/cp_ab']
        chkf.move('mat/cp_ab_gzip', 'mat/cp_ab')
        mat_cp_bb_gzip = chkf.create_dataset('mat/cp_bb_gzip', shape=(nocc_b, nvir_b, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nvir_b, nocc_b, nvir_b), compression="gzip", compression_opts=compress_level)
        for i in range(nocc_b):
            mat_cp_bb_gzip[i, :, :, :] = chkf['mat/cp_bb'][i, :, :, :]
        del chkf['mat/cp_bb']
        chkf.move('mat/cp_bb_gzip', 'mat/cp_bb')
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"mat_cp dataset compression time: {t1 - t0:.2f} seconds")
    return 0

def mat_orbs_create_raw(filename, mpi=True):
    t0 = time.time()
    if mpi == True:
        chkf = h5py.File(filename, 'a', driver='mpio', comm=comm)
    else:
        chkf = h5py.File(filename, 'a')
    nmo = chkf['scf/nmo'][()]
    nocc_a = chkf['scf/nocc_a'][()]
    nvir_a = chkf['scf/nvir_a'][()]
    chkf.create_dataset("mat/fukui_aa", shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a))
    chkf.create_dataset("mat/eta_aa", shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a))
    chkf.create_dataset("mat/eta_4f_aa", shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo))
    chkf.create_dataset("mat/eta_xx_aa", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo))
    if chkf['scf/wfntyp'][()] == b'U':
        nocc_b = chkf['scf/nocc_b'][()]
        nvir_b = chkf['scf/nvir_b'][()]
        chkf.create_dataset("mat/fukui_ab", shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b))
        chkf.create_dataset("mat/fukui_ba", shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a))
        chkf.create_dataset("mat/fukui_bb", shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b))
        chkf.create_dataset("mat/eta_ab", shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b))
        chkf.create_dataset("mat/eta_ba", shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a))
        chkf.create_dataset("mat/eta_bb", shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b))
        chkf.create_dataset("mat/eta_4f_ab", shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo))
        chkf.create_dataset("mat/eta_4f_ba", shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo))
        chkf.create_dataset("mat/eta_4f_bb", shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo))
        chkf.create_dataset("mat/eta_xx_bb", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo))
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"mat_orbs dataset creation time: {t1 - t0:.2f} seconds")
    return 0

def mat_orbs_compress_gzip(filename, mpi=False):
    t0 = time.time()
    assert mpi == False
    chkf = h5py.File(filename, 'a')
    nmo = chkf['scf/nmo'][()]
    nocc_a = chkf['scf/nocc_a'][()]
    nvir_a = chkf['scf/nvir_a'][()]
    mat_fukui_aa_gzip = chkf.create_dataset('mat/fukui_aa_gzip', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), compression="gzip", compression_opts=compress_level)
    for i in range(nmo):
        mat_fukui_aa_gzip[i, :, :] = chkf['mat/fukui_aa'][i, :, :]
    del chkf['mat/fukui_aa']
    chkf.move('mat/fukui_aa_gzip', 'mat/fukui_aa')
    mat_eta_aa_gzip = chkf.create_dataset('mat/eta_aa_gzip', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), compression="gzip", compression_opts=compress_level)
    for i in range(nmo):
        mat_eta_aa_gzip[i, :, :] = chkf['mat/eta_aa'][i, :, :]
    del chkf['mat/eta_aa']
    chkf.move('mat/eta_aa_gzip', 'mat/eta_aa')
    mat_eta_4f_aa_gzip = chkf.create_dataset('mat/eta_4f_aa_gzip', shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), compression="gzip", compression_opts=compress_level)
    for i in range(nmo):
        mat_eta_4f_aa_gzip[i, :] = chkf['mat/eta_4f_aa'][i, :]
    del chkf['mat/eta_4f_aa']
    chkf.move('mat/eta_4f_aa_gzip', 'mat/eta_4f_aa')
    mat_eta_xx_aa_gzip = chkf.create_dataset('mat/eta_xx_aa_gzip', shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo), compression="gzip", compression_opts=compress_level)
    for i in range(nmo):
        mat_eta_xx_aa_gzip[i, :, :] = chkf['mat/eta_xx_aa'][i, :, :]
    del chkf['mat/eta_xx_aa']
    chkf.move('mat/eta_xx_aa_gzip', 'mat/eta_xx_aa')
    if chkf['scf/wfntyp'][()] == b'U':
        nocc_b = chkf['scf/nocc_b'][()]
        nvir_b = chkf['scf/nvir_b'][()]
        mat_fukui_ab_gzip = chkf.create_dataset('mat/fukui_ab_gzip', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_fukui_ab_gzip[i, :, :] = chkf['mat/fukui_ab'][i, :, :]
        del chkf['mat/fukui_ab']
        chkf.move('mat/fukui_ab_gzip', 'mat/fukui_ab')
        mat_fukui_ba_gzip = chkf.create_dataset('mat/fukui_ba_gzip', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_fukui_ba_gzip[i, :, :] = chkf['mat/fukui_ba'][i, :, :]
        del chkf['mat/fukui_ba']
        chkf.move('mat/fukui_ba_gzip', 'mat/fukui_ba')
        mat_fukui_bb_gzip = chkf.create_dataset('mat/fukui_bb_gzip', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_fukui_bb_gzip[i, :, :] = chkf['mat/fukui_bb'][i, :, :]
        del chkf['mat/fukui_bb']
        chkf.move('mat/fukui_bb_gzip', 'mat/fukui_bb')
        mat_eta_ab_gzip = chkf.create_dataset('mat/eta_ab_gzip', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_eta_ab_gzip[i, :, :] = chkf['mat/eta_ab'][i, :, :]
        del chkf['mat/eta_ab']
        chkf.move('mat/eta_ab_gzip', 'mat/eta_ab')
        mat_eta_ba_gzip = chkf.create_dataset('mat/eta_ba_gzip', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_eta_ba_gzip[i, :, :] = chkf['mat/eta_ba'][i, :, :]
        del chkf['mat/eta_ba']
        chkf.move('mat/eta_ba_gzip', 'mat/eta_ba')
        mat_eta_bb_gzip = chkf.create_dataset('mat/eta_bb_gzip', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_eta_bb_gzip[i, :, :] = chkf['mat/eta_bb'][i, :, :]
        del chkf['mat/eta_bb']
        chkf.move('mat/eta_bb_gzip', 'mat/eta_bb')
        mat_eta_4f_ab_gzip = chkf.create_dataset('mat/eta_4f_ab_gzip', shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_eta_4f_ab_gzip[i, :] = chkf['mat/eta_4f_ab'][i, :]
        del chkf['mat/eta_4f_ab']
        chkf.move('mat/eta_4f_ab_gzip', 'mat/eta_4f_ab')
        mat_eta_4f_ba_gzip = chkf.create_dataset('mat/eta_4f_ba_gzip', shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_eta_4f_ba_gzip[i, :] = chkf['mat/eta_4f_ba'][i, :]
        del chkf['mat/eta_4f_ba']
        chkf.move('mat/eta_4f_ba_gzip', 'mat/eta_4f_ba')
        mat_eta_4f_bb_gzip = chkf.create_dataset('mat/eta_4f_bb_gzip', shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_eta_4f_bb_gzip[i, :] = chkf['mat/eta_4f_bb'][i, :]
        del chkf['mat/eta_4f_bb']
        chkf.move('mat/eta_4f_bb_gzip', 'mat/eta_4f_bb')
        mat_eta_xx_bb_gzip = chkf.create_dataset('mat/eta_xx_bb_gzip', shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_eta_xx_bb_gzip[i, :, :] = chkf['mat/eta_xx_bb'][i, :, :]
        del chkf['mat/eta_xx_bb']
        chkf.move('mat/eta_xx_bb_gzip', 'mat/eta_xx_bb')
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"mat_orbs dataset compression time: {t1 - t0:.2f} seconds")
    return 0

def mat_aom_create_raw(filename, mpi=True):
    t0 = time.time()
    if mpi == True:
        chkf = h5py.File(filename, 'a', driver='mpio', comm=comm)
    else:
        chkf = h5py.File(filename, 'a')
    natom = chkf['scf/natom'][()]
    nocc_a = chkf['scf/nocc_a'][()]
    nvir_a = chkf['scf/nvir_a'][()]
    chkf.create_dataset("mat/aom_a", shape=(natom, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a))
    chkf.create_dataset("mat/ffaom_a", shape=(natom, nocc_a + nvir_a), dtype=np.float64, chunks=(1, nocc_a + nvir_a))
    if chkf['scf/wfntyp'][()] == b'U':
        nocc_b = chkf['scf/nocc_b'][()]
        nvir_b = chkf['scf/nvir_b'][()]
        chkf.create_dataset("mat/aom_b", shape=(natom, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b))
        chkf.create_dataset("mat/ffaom_b", shape=(natom, nocc_b + nvir_b), dtype=np.float64, chunks=(1, nocc_b + nvir_b))
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"mat_aom dataset creation time: {t1 - t0:.2f} seconds")
    return 0

def mat_aom_compress_gzip(filename, mpi=False):
    t0 = time.time()
    assert mpi == False
    chkf = h5py.File(filename, 'a')
    natom = chkf['scf/natom'][()]
    nocc_a = chkf['scf/nocc_a'][()]
    nvir_a = chkf['scf/nvir_a'][()]
    aom_a_gzip = chkf.create_dataset('mat/aom_a_gzip', shape=(natom, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), compression="gzip", compression_opts=compress_level)
    for i in range(natom):
        aom_a_gzip[i, :, :] = chkf['mat/aom_a'][i, :, :]
    del chkf['mat/aom_a']
    chkf.move('mat/aom_a_gzip', 'mat/aom_a')
    ffaom_a_gzip = chkf.create_dataset('mat/ffaom_a_gzip', shape=(natom, nocc_a + nvir_a), dtype=np.float64, chunks=(1, nocc_a + nvir_a), compression="gzip", compression_opts=compress_level)
    for i in range(natom):
        ffaom_a_gzip[i, :] = chkf['mat/ffaom_a'][i, :]
    del chkf['mat/ffaom_a']
    chkf.move('mat/ffaom_a_gzip', 'mat/ffaom_a')
    if chkf['scf/wfntyp'][()] == b'U':
        nocc_b = chkf['scf/nocc_b'][()]
        nvir_b = chkf['scf/nvir_b'][()]
        aom_b_gzip = chkf.create_dataset('mat/aom_b_gzip', shape=(natom, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), compression="gzip", compression_opts=compress_level)
        for i in range(natom):
            aom_b_gzip[i, :, :] = chkf['mat/aom_b'][i, :, :]
        del chkf['mat/aom_b']
        chkf.move('mat/aom_b_gzip', 'mat/aom_b')
        ffaom_b_gzip = chkf.create_dataset('mat/ffaom_b_gzip', shape=(natom, nocc_b + nvir_b), dtype=np.float64, chunks=(1, nocc_b + nvir_b), compression="gzip", compression_opts=compress_level)
        for i in range(natom):
            ffaom_b_gzip[i, :] = chkf['mat/ffaom_b'][i, :]
        del chkf['mat/ffaom_b']
        chkf.move('mat/ffaom_b_gzip', 'mat/ffaom_b')
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"mat_aom dataset compression time: {t1 - t0:.2f} seconds")
    return 0

def mat_u_create_raw(filename, mpi=True):
    t0 = time.time()
    if mpi == True:
        chkf = h5py.File(filename, 'a', driver='mpio', comm=comm)
    else:
        chkf = h5py.File(filename, 'a')
    natom = chkf['scf/natom'][()]
    nmo = chkf['scf/nmo'][()]
    nocc_a = chkf['scf/nocc_a'][()]
    nvir_a = chkf['scf/nvir_a'][()]
    chkf.create_dataset("mat/u_ms_a", shape=(natom, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a))
    chkf.create_dataset("mat/u_mk_aa", shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a))
    if chkf['scf/wfntyp'][()] == b'U':
        nocc_b = chkf['scf/nocc_b'][()]
        nvir_b = chkf['scf/nvir_b'][()]
        chkf.create_dataset("mat/u_ms_b", shape=(natom, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b))
        chkf.create_dataset("mat/u_mk_ab", shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b))
        chkf.create_dataset("mat/u_mk_ba", shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a))
        chkf.create_dataset("mat/u_mk_bb", shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b))
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"mat_u dataset creation time: {t1 - t0:.2f} seconds")
    return 0

def mat_u_compress_gzip(filename, mpi=False):
    t0 = time.time()
    assert mpi == False
    chkf = h5py.File(filename, 'a')  
    natom = chkf['scf/natom'][()]
    nmo = chkf['scf/nmo'][()]
    nocc_a = chkf['scf/nocc_a'][()]
    nvir_a = chkf['scf/nvir_a'][()]
    mat_u_ms_a_gzip = chkf.create_dataset('mat/u_ms_a_gzip', shape=(natom, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), compression="gzip", compression_opts=compress_level)
    for i in range(natom):
        mat_u_ms_a_gzip[i, :, :] = chkf['mat/u_ms_a'][i, :, :]
    del chkf['mat/u_ms_a']
    chkf.move('mat/u_ms_a_gzip', 'mat/u_ms_a')
    mat_u_mk_aa_gzip = chkf.create_dataset('mat/u_mk_aa_gzip', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), compression="gzip", compression_opts=compress_level)
    for i in range(nmo):
        mat_u_mk_aa_gzip[i, :, :] = chkf['mat/u_mk_aa'][i, :, :]
    del chkf['mat/u_mk_aa']
    chkf.move('mat/u_mk_aa_gzip', 'mat/u_mk_aa')
    if chkf['scf/wfntyp'][()] == b'U':
        nocc_b = chkf['scf/nocc_b'][()]
        nvir_b = chkf['scf/nvir_b'][()]
        mat_u_ms_b_gzip = chkf.create_dataset('mat/u_ms_b_gzip', shape=(natom, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), compression="gzip", compression_opts=compress_level)
        for i in range(natom):
            mat_u_ms_b_gzip[i, :, :] = chkf['mat/u_ms_b'][i, :, :]
        del chkf['mat/u_ms_b']
        chkf.move('mat/u_ms_b_gzip', 'mat/u_ms_b')
        mat_u_mk_ab_gzip = chkf.create_dataset('mat/u_mk_ab_gzip', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_u_mk_ab_gzip[i, :, :] = chkf['mat/u_mk_ab'][i, :, :]
        del chkf['mat/u_mk_ab']
        chkf.move('mat/u_mk_ab_gzip', 'mat/u_mk_ab')
        mat_u_mk_ba_gzip = chkf.create_dataset('mat/u_mk_ba_gzip', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_u_mk_ba_gzip[i, :, :] = chkf['mat/u_mk_ba'][i, :, :]
        del chkf['mat/u_mk_ba']
        chkf.move('mat/u_mk_ba_gzip', 'mat/u_mk_ba')
        mat_u_mk_bb_gzip = chkf.create_dataset('mat/u_mk_bb_gzip', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_u_mk_bb_gzip[i, :, :] = chkf['mat/u_mk_bb'][i, :, :]
        del chkf['mat/u_mk_bb']
        chkf.move('mat/u_mk_bb_gzip', 'mat/u_mk_bb')
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"mat_u dataset compression time: {t1 - t0:.2f} seconds")
    return 0
    
def fmat_create_raw(filename, mpi=True):
    t0 = time.time()
    if mpi == True:
        chkf = h5py.File(filename, 'a', driver='mpio', comm=comm)
    else:
        chkf = h5py.File(filename, 'a')
    nmo = chkf['scf/nmo'][()]
    chkf.create_dataset("mat/fmat_aa", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo))
    if chkf['scf/wfntyp'][()] == b'U':
        chkf.create_dataset("mat/fmat_ab", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo))
        chkf.create_dataset("mat/fmat_ba", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo))
        chkf.create_dataset("mat/fmat_bb", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo))
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"fmat dataset creation time: {t1 - t0:.2f} seconds")
    return 0

def fmat_compress_gzip(filename, mpi=False):
    t0 = time.time()
    assert mpi == False
    chkf = h5py.File(filename, 'a')  
    nmo = chkf['scf/nmo'][()]
    fmat_aa_gzip = chkf.create_dataset('mat/fmat_aa_gzip', shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo), compression="gzip", compression_opts=compress_level)
    for i in range(nmo):
        fmat_aa_gzip[i, :, :] = chkf['mat/fmat_aa'][i, :, :]
    del chkf['mat/fmat_aa']
    chkf.move('mat/fmat_aa_gzip', 'mat/fmat_aa')
    if chkf['scf/wfntyp'][()] == b'U':
        fmat_ab_gzip = chkf.create_dataset('mat/fmat_ab_gzip', shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            fmat_ab_gzip[i, :, :] = chkf['mat/fmat_ab'][i, :, :]
        del chkf['mat/fmat_ab']
        chkf.move('mat/fmat_ab_gzip', 'mat/fmat_ab')
        fmat_ba_gzip = chkf.create_dataset('mat/fmat_ba_gzip', shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            fmat_ba_gzip[i, :, :] = chkf['mat/fmat_ba'][i, :, :]
        del chkf['mat/fmat_ba']
        chkf.move('mat/fmat_ba_gzip', 'mat/fmat_ba')
        fmat_bb_gzip = chkf.create_dataset('mat/fmat_bb_gzip', shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            fmat_bb_gzip[i, :, :] = chkf['mat/fmat_bb'][i, :, :]
        del chkf['mat/fmat_bb']
        chkf.move('mat/fmat_bb_gzip', 'mat/fmat_bb')
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"fmat dataset compression time: {t1 - t0:.2f} seconds")
    return 0

def cdft_create_compress(filename, mpi=False):
    t0 = time.time()
    assert mpi == False
    chkf = h5py.File(filename, 'a')
    natom = chkf['scf/natom'][()]
    nmo = chkf['scf/nmo'][()]
    chkf.create_dataset("cdft/lrf_a", shape=(natom, natom), dtype=np.float64, chunks=(natom, natom), compression="gzip", compression_opts=compress_level)
    chkf.create_dataset("cdft/ff_a", shape=(natom, nmo), dtype=np.float64, chunks=(natom, nmo), compression="gzip", compression_opts=compress_level)
    chkf.create_dataset("cdft/eta_aa", shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), compression="gzip", compression_opts=compress_level)
    if chkf['scf/wfntyp'][()] == b'U':
        chkf.create_dataset("cdft/lrf_b", shape=(natom, natom), dtype=np.float64, chunks=(natom, natom), compression="gzip", compression_opts=compress_level)
        chkf.create_dataset("cdft/ff_b", shape=(natom, nmo), dtype=np.float64, chunks=(natom, nmo), compression="gzip", compression_opts=compress_level)
        chkf.create_dataset("cdft/eta_ab", shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), compression="gzip", compression_opts=compress_level)
        chkf.create_dataset("cdft/eta_ba", shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), compression="gzip", compression_opts=compress_level)
        chkf.create_dataset("cdft/eta_bb", shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), compression="gzip", compression_opts=compress_level)
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"cdft dataset creation time: {t1 - t0:.2f} seconds")
    return 0






