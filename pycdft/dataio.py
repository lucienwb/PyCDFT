import time
import h5py
import numpy as np
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

compress_level = 6

def eri_create_raw(filename, mpi=True):
    t0 = time.time()
    if mpi == True:
        chkf = h5py.File(filename, 'a', driver='mpio', comm=comm)
    else:
        chkf = h5py.File(filename, 'a')
    nmo = chkf['nmo'][()]
    chkf.create_dataset("eri", shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=(nmo, nmo, nmo, nmo))
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"ERI dataset creation time: {t1 - t0:.2f} seconds")
    return 0

def eri_compress_gzip(filename, mpi=False):
    t0 = time.time()
    assert mpi == False
    chkf = h5py.File(filename, 'a')  
    nmo = chkf['nmo'][()]
    eri = chkf["eri"]
    eri_gzip = chkf.create_dataset("eri_gzip", shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo, nmo), compression="gzip", compression_opts=compress_level)
    for i in range(nmo):
        eri_gzip[i, :, :, :] = eri[i, :, :, :]
    del chkf["eri"]
    chkf.move("eri_gzip", "eri")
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
    nmo = chkf['nmo'][()]
    chkf.create_dataset("pqrs_aa", shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=(nmo, nmo, nmo, nmo))
    if chkf['wfntyp'][()] == b'U':
        chkf.create_dataset("pqrs_ab", shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=(nmo, nmo, nmo, nmo))
        chkf.create_dataset("pqrs_bb", shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=(nmo, nmo, nmo, nmo))
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"pqrs dataset creation time: {t1 - t0:.2f} seconds")
    return 0

def pqrs_compress_gzip(filename, mpi=False):
    t0 = time.time()
    assert mpi == False
    chkf = h5py.File(filename, 'a')  
    nmo = chkf['nmo'][()]
    pqrs_aa_gzip = chkf.create_dataset('pqrs_aa_gzip', shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo, nmo), compression="gzip", compression_opts=compress_level)
    for i in range(nmo):
        pqrs_aa_gzip[i, :, :, :] = chkf['pqrs_aa'][i, :, :, :]
    del chkf['pqrs_aa']
    chkf.move('pqrs_aa_gzip', 'pqrs_aa')
    if chkf['wfntyp'][()] == b'U':
        pqrs_ab_gzip = chkf.create_dataset('pqrs_ab_gzip', shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo, nmo), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            pqrs_ab_gzip[i, :, :, :] = chkf['pqrs_ab'][i, :, :, :]
        del chkf['pqrs_ab']
        chkf.move('pqrs_ab_gzip', 'pqrs_ab')
        pqrs_bb_gzip = chkf.create_dataset('pqrs_bb_gzip', shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo, nmo), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            pqrs_bb_gzip[i, :, :, :] = chkf['pqrs_bb'][i, :, :, :]
        del chkf['pqrs_bb']
        chkf.move('pqrs_bb_gzip', 'pqrs_bb')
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
    nocc_a = chkf['nocc_a'][()]
    nvir_a = chkf['nvir_a'][()]
    chkf.create_dataset("mat_cp_aa", shape=(nocc_a, nvir_a, nocc_a, nvir_a), dtype=np.float64, chunks=(nocc_a, nvir_a, nocc_a, nvir_a))
    if chkf['wfntyp'][()] == b'U':
        nocc_b = chkf['nocc_b'][()]
        nvir_b = chkf['nvir_b'][()]
        chkf.create_dataset("mat_cp_ab", shape=(nocc_a, nvir_a, nocc_b, nvir_b), dtype=np.float64, chunks=(nocc_a, nvir_a, nocc_b, nvir_b))
        chkf.create_dataset("mat_cp_bb", shape=(nocc_b, nvir_b, nocc_b, nvir_b), dtype=np.float64, chunks=(nocc_b, nvir_b, nocc_b, nvir_b))
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"mat_cp dataset creation time: {t1 - t0:.2f} seconds")
    return 0

def mat_cp_compress_gzip(filename, mpi=False):
    t0 = time.time()
    assert mpi == False
    chkf = h5py.File(filename, 'a')  
    nocc_a = chkf['nocc_a'][()]
    nvir_a = chkf['nvir_a'][()]
    mat_cp_aa_gzip = chkf.create_dataset('mat_cp_aa_gzip', shape=(nocc_a, nvir_a, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nvir_a, nocc_a, nvir_a), compression="gzip", compression_opts=compress_level)
    for i in range(nocc_a):
        mat_cp_aa_gzip[i, :, :, :] = chkf['mat_cp_aa'][i, :, :, :]
    del chkf['mat_cp_aa']
    chkf.move('mat_cp_aa_gzip', 'mat_cp_aa')
    if chkf['wfntyp'][()] == b'U':
        nocc_b = chkf['nocc_b'][()]
        nvir_b = chkf['nvir_b'][()]
        mat_cp_ab_gzip = chkf.create_dataset('mat_cp_ab_gzip', shape=(nocc_a, nvir_a, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nvir_a, nocc_b, nvir_b), compression="gzip", compression_opts=compress_level)
        for i in range(nocc_a):
            mat_cp_ab_gzip[i, :, :, :] = chkf['mat_cp_ab'][i, :, :, :]
        del chkf['mat_cp_ab']
        chkf.move('mat_cp_ab_gzip', 'mat_cp_ab')
        mat_cp_bb_gzip = chkf.create_dataset('mat_cp_bb_gzip', shape=(nocc_b, nvir_b, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nvir_b, nocc_b, nvir_b), compression="gzip", compression_opts=compress_level)
        for i in range(nocc_b):
            mat_cp_bb_gzip[i, :, :, :] = chkf['mat_cp_bb'][i, :, :, :]
        del chkf['mat_cp_bb']
        chkf.move('mat_cp_bb_gzip', 'mat_cp_bb')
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
    nmo = chkf['nmo'][()]
    nocc_a = chkf['nocc_a'][()]
    nvir_a = chkf['nvir_a'][()]
    chkf.create_dataset("mat_fukui_aa", shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(nmo, nocc_a, nvir_a))
    chkf.create_dataset("mat_eta_aa", shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(nmo, nocc_a, nvir_a))
    chkf.create_dataset("mat_eta_4f_aa", shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo))
    chkf.create_dataset("mat_eta_xx_aa", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(nmo, nmo, nmo))
    if chkf['wfntyp'][()] == b'U':
        nocc_b = chkf['nocc_b'][()]
        nvir_b = chkf['nvir_b'][()]
        chkf.create_dataset("mat_fukui_ab", shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(nmo, nocc_b, nvir_b))
        chkf.create_dataset("mat_fukui_ba", shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(nmo, nocc_a, nvir_a))
        chkf.create_dataset("mat_fukui_bb", shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(nmo, nocc_b, nvir_b))
        chkf.create_dataset("mat_eta_ab", shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(nmo, nocc_b, nvir_b))
        chkf.create_dataset("mat_eta_ba", shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(nmo, nocc_a, nvir_a))
        chkf.create_dataset("mat_eta_bb", shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(nmo, nocc_b, nvir_b))
        chkf.create_dataset("mat_eta_4f_ab", shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo))
        chkf.create_dataset("mat_eta_4f_ba", shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo))
        chkf.create_dataset("mat_eta_4f_bb", shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo))
        chkf.create_dataset("mat_eta_xx_bb", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(nmo, nmo, nmo))
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"mat_orbs dataset creation time: {t1 - t0:.2f} seconds")
    return 0

def mat_orbs_compress_gzip(filename, mpi=False):
    t0 = time.time()
    assert mpi == False
    chkf = h5py.File(filename, 'a')
    nmo = chkf['nmo'][()]
    nocc_a = chkf['nocc_a'][()]
    nvir_a = chkf['nvir_a'][()]
    mat_fukui_aa_gzip = chkf.create_dataset('mat_fukui_aa_gzip', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), compression="gzip", compression_opts=compress_level)
    for i in range(nmo):
        mat_fukui_aa_gzip[i, :, :] = chkf['mat_fukui_aa'][i, :, :]
    del chkf['mat_fukui_aa']
    chkf.move('mat_fukui_aa_gzip', 'mat_fukui_aa')
    mat_eta_aa_gzip = chkf.create_dataset('mat_eta_aa_gzip', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), compression="gzip", compression_opts=compress_level)
    for i in range(nmo):
        mat_eta_aa_gzip[i, :, :] = chkf['mat_eta_aa'][i, :, :]
    del chkf['mat_eta_aa']
    chkf.move('mat_eta_aa_gzip', 'mat_eta_aa')
    mat_eta_4f_aa_gzip = chkf.create_dataset('mat_eta_4f_aa_gzip', shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), compression="gzip", compression_opts=compress_level)
    for i in range(nmo):
        mat_eta_4f_aa_gzip[i, :] = chkf['mat_eta_4f_aa'][i, :]
    del chkf['mat_eta_4f_aa']
    chkf.move('mat_eta_4f_aa_gzip', 'mat_eta_4f_aa')
    mat_eta_xx_aa_gzip = chkf.create_dataset('mat_eta_xx_aa_gzip', shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo), compression="gzip", compression_opts=compress_level)
    for i in range(nmo):
        mat_eta_xx_aa_gzip[i, :, :] = chkf['mat_eta_xx_aa'][i, :, :]
    del chkf['mat_eta_xx_aa']
    chkf.move('mat_eta_xx_aa_gzip', 'mat_eta_xx_aa')
    if chkf['wfntyp'][()] == b'U':
        nocc_b = chkf['nocc_b'][()]
        nvir_b = chkf['nvir_b'][()]
        mat_fukui_ab_gzip = chkf.create_dataset('mat_fukui_ab_gzip', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_fukui_ab_gzip[i, :, :] = chkf['mat_fukui_ab'][i, :, :]
        del chkf['mat_fukui_ab']
        chkf.move('mat_fukui_ab_gzip', 'mat_fukui_ab')
        mat_fukui_ba_gzip = chkf.create_dataset('mat_fukui_ba_gzip', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_fukui_ba_gzip[i, :, :] = chkf['mat_fukui_ba'][i, :, :]
        del chkf['mat_fukui_ba']
        chkf.move('mat_fukui_ba_gzip', 'mat_fukui_ba')
        mat_fukui_bb_gzip = chkf.create_dataset('mat_fukui_bb_gzip', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_fukui_bb_gzip[i, :, :] = chkf['mat_fukui_bb'][i, :, :]
        del chkf['mat_fukui_bb']
        chkf.move('mat_fukui_bb_gzip', 'mat_fukui_bb')
        mat_eta_ab_gzip = chkf.create_dataset('mat_eta_ab_gzip', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_eta_ab_gzip[i, :, :] = chkf['mat_eta_ab'][i, :, :]
        del chkf['mat_eta_ab']
        chkf.move('mat_eta_ab_gzip', 'mat_eta_ab')
        mat_eta_ba_gzip = chkf.create_dataset('mat_eta_ba_gzip', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_eta_ba_gzip[i, :, :] = chkf['mat_eta_ba'][i, :, :]
        del chkf['mat_eta_ba']
        chkf.move('mat_eta_ba_gzip', 'mat_eta_ba')
        mat_eta_bb_gzip = chkf.create_dataset('mat_eta_bb_gzip', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_eta_bb_gzip[i, :, :] = chkf['mat_eta_bb'][i, :, :]
        del chkf['mat_eta_bb']
        chkf.move('mat_eta_bb_gzip', 'mat_eta_bb')
        mat_eta_4f_ab_gzip = chkf.create_dataset('mat_eta_4f_ab_gzip', shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_eta_4f_ab_gzip[i, :] = chkf['mat_eta_4f_ab'][i, :]
        del chkf['mat_eta_4f_ab']
        chkf.move('mat_eta_4f_ab_gzip', 'mat_eta_4f_ab')
        mat_eta_4f_ba_gzip = chkf.create_dataset('mat_eta_4f_ba_gzip', shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_eta_4f_ba_gzip[i, :] = chkf['mat_eta_4f_ba'][i, :]
        del chkf['mat_eta_4f_ba']
        chkf.move('mat_eta_4f_ba_gzip', 'mat_eta_4f_ba')
        mat_eta_4f_bb_gzip = chkf.create_dataset('mat_eta_4f_bb_gzip', shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_eta_4f_bb_gzip[i, :] = chkf['mat_eta_4f_bb'][i, :]
        del chkf['mat_eta_4f_bb']
        chkf.move('mat_eta_4f_bb_gzip', 'mat_eta_4f_bb')
        mat_eta_xx_bb_gzip = chkf.create_dataset('mat_eta_xx_bb_gzip', shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_eta_xx_bb_gzip[i, :, :] = chkf['mat_eta_xx_bb'][i, :, :]
        del chkf['mat_eta_xx_bb']
        chkf.move('mat_eta_xx_bb_gzip', 'mat_eta_xx_bb')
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
    natom = chkf['natom'][()]
    nocc_a = chkf['nocc_a'][()]
    nvir_a = chkf['nvir_a'][()]
    chkf.create_dataset("aom_a", shape=(natom, nocc_a, nvir_a), dtype=np.float64, chunks=(natom, nocc_a, nvir_a))
    chkf.create_dataset("ffaom_a", shape=(natom, nocc_a + nvir_a), dtype=np.float64, chunks=(natom, nocc_a + nvir_a))
    if chkf['wfntyp'][()] == b'U':
        nocc_b = chkf['nocc_b'][()]
        nvir_b = chkf['nvir_b'][()]
        chkf.create_dataset("aom_b", shape=(natom, nocc_b, nvir_b), dtype=np.float64, chunks=(natom, nocc_b, nvir_b))
        chkf.create_dataset("ffaom_b", shape=(natom, nocc_b + nvir_b), dtype=np.float64, chunks=(natom, nocc_b + nvir_b))
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"mat_aom dataset creation time: {t1 - t0:.2f} seconds")
    return 0

def mat_aom_compress_gzip(filename, mpi=False):
    t0 = time.time()
    assert mpi == False
    chkf = h5py.File(filename, 'a')  
    natom = chkf['natom'][()]
    nocc_a = chkf['nocc_a'][()]
    nvir_a = chkf['nvir_a'][()]
    aom_a_gzip = chkf.create_dataset('aom_a_gzip', shape=(natom, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), compression="gzip", compression_opts=compress_level)
    for i in range(natom):
        aom_a_gzip[i, :, :] = chkf['aom_a'][i, :, :]
    del chkf['aom_a']
    chkf.move('aom_a_gzip', 'aom_a')
    ffaom_a_gzip = chkf.create_dataset('ffaom_a_gzip', shape=(natom, nocc_a + nvir_a), dtype=np.float64, chunks=(1, nocc_a + nvir_a), compression="gzip", compression_opts=compress_level)
    for i in range(natom):
        ffaom_a_gzip[i, :] = chkf['ffaom_a'][i, :]
    del chkf['ffaom_a']
    chkf.move('ffaom_a_gzip', 'ffaom_a')
    if chkf['wfntyp'][()] == b'U':
        nocc_b = chkf['nocc_b'][()]
        nvir_b = chkf['nvir_b'][()]
        aom_b_gzip = chkf.create_dataset('aom_b_gzip', shape=(natom, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), compression="gzip", compression_opts=compress_level)
        for i in range(natom):
            aom_b_gzip[i, :, :] = chkf['aom_b'][i, :, :]
        del chkf['aom_b']
        chkf.move('aom_b_gzip', 'aom_b')
        ffaom_b_gzip = chkf.create_dataset('ffaom_b_gzip', shape=(natom, nocc_b + nvir_b), dtype=np.float64, chunks=(1, nocc_b + nvir_b), compression="gzip", compression_opts=compress_level)
        for i in range(natom):
            ffaom_b_gzip[i, :] = chkf['ffaom_b'][i, :]
        del chkf['ffaom_b']
        chkf.move('ffaom_b_gzip', 'ffaom_b')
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
    natom = chkf['natom'][()]
    nmo = chkf['nmo'][()]
    nocc_a = chkf['nocc_a'][()]
    nvir_a = chkf['nvir_a'][()]
    chkf.create_dataset("mat_u_ms_a", shape=(natom, nocc_a, nvir_a), dtype=np.float64, chunks=(natom, nocc_a, nvir_a))
    chkf.create_dataset("mat_u_mk_aa", shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(nmo, nocc_a, nvir_a))
    if chkf['wfntyp'][()] == b'U':
        nocc_b = chkf['nocc_b'][()]
        nvir_b = chkf['nvir_b'][()]
        chkf.create_dataset("mat_u_ms_b", shape=(natom, nocc_b, nvir_b), dtype=np.float64, chunks=(natom, nocc_b, nvir_b))
        chkf.create_dataset("mat_u_mk_ab", shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(nmo, nocc_b, nvir_b))
        chkf.create_dataset("mat_u_mk_ba", shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(nmo, nocc_a, nvir_a))
        chkf.create_dataset("mat_u_mk_bb", shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(nmo, nocc_b, nvir_b))
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"mat_u dataset creation time: {t1 - t0:.2f} seconds")
    return 0
    
def mat_u_compress_gzip(filename, mpi=False):
    t0 = time.time()
    assert mpi == False
    chkf = h5py.File(filename, 'a')  
    natom = chkf['natom'][()]
    nmo = chkf['nmo'][()]
    nocc_a = chkf['nocc_a'][()]
    nvir_a = chkf['nvir_a'][()]
    mat_u_ms_a_gzip = chkf.create_dataset('mat_u_ms_a_gzip', shape=(natom, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), compression="gzip", compression_opts=compress_level)
    for i in range(natom):
        mat_u_ms_a_gzip[i, :, :] = chkf['mat_u_ms_a'][i, :, :]
    del chkf['mat_u_ms_a']
    chkf.move('mat_u_ms_a_gzip', 'mat_u_ms_a')
    mat_u_mk_aa_gzip = chkf.create_dataset('mat_u_mk_aa_gzip', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), compression="gzip", compression_opts=compress_level)
    for i in range(nmo):
        mat_u_mk_aa_gzip[i, :, :] = chkf['mat_u_mk_aa'][i, :, :]
    del chkf['mat_u_mk_aa']
    chkf.move('mat_u_mk_aa_gzip', 'mat_u_mk_aa')
    if chkf['wfntyp'][()] == b'U':
        nocc_b = chkf['nocc_b'][()]
        nvir_b = chkf['nvir_b'][()]
        mat_u_ms_b_gzip = chkf.create_dataset('mat_u_ms_b_gzip', shape=(natom, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), compression="gzip", compression_opts=compress_level)
        for i in range(natom):
            mat_u_ms_b_gzip[i, :, :] = chkf['mat_u_ms_b'][i, :, :]
        del chkf['mat_u_ms_b']
        chkf.move('mat_u_ms_b_gzip', 'mat_u_ms_b')
        mat_u_mk_ab_gzip = chkf.create_dataset('mat_u_mk_ab_gzip', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_u_mk_ab_gzip[i, :, :] = chkf['mat_u_mk_ab'][i, :, :]
        del chkf['mat_u_mk_ab']
        chkf.move('mat_u_mk_ab_gzip', 'mat_u_mk_ab')
        mat_u_mk_ba_gzip = chkf.create_dataset('mat_u_mk_ba_gzip', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_u_mk_ba_gzip[i, :, :] = chkf['mat_u_mk_ba'][i, :, :]
        del chkf['mat_u_mk_ba']
        chkf.move('mat_u_mk_ba_gzip', 'mat_u_mk_ba')
        mat_u_mk_bb_gzip = chkf.create_dataset('mat_u_mk_bb_gzip', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            mat_u_mk_bb_gzip[i, :, :] = chkf['mat_u_mk_bb'][i, :, :]
        del chkf['mat_u_mk_bb']
        chkf.move('mat_u_mk_bb_gzip', 'mat_u_mk_bb')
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
    nmo = chkf['nmo'][()]
    chkf.create_dataset("fmat_aa", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(nmo, nmo, nmo))
    if chkf['wfntyp'][()] == b'U':
        chkf.create_dataset("fmat_ab", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(nmo, nmo, nmo))
        chkf.create_dataset("fmat_ba", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(nmo, nmo, nmo))
        chkf.create_dataset("fmat_bb", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(nmo, nmo, nmo))
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"fmat dataset creation time: {t1 - t0:.2f} seconds")
    return 0

def fmat_compress_gzip(filename, mpi=False):
    t0 = time.time()
    assert mpi == False
    chkf = h5py.File(filename, 'a')  
    nmo = chkf['nmo'][()]
    fmat_aa_gzip = chkf.create_dataset('fmat_aa_gzip', shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo), compression="gzip", compression_opts=compress_level)
    for i in range(nmo):
        fmat_aa_gzip[i, :, :] = chkf['fmat_aa'][i, :, :]
    del chkf['fmat_aa']
    chkf.move('fmat_aa_gzip', 'fmat_aa')
    if chkf['wfntyp'][()] == b'U':
        fmat_ab_gzip = chkf.create_dataset('fmat_ab_gzip', shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            fmat_ab_gzip[i, :, :] = chkf['fmat_ab'][i, :, :]
        del chkf['fmat_ab']
        chkf.move('fmat_ab_gzip', 'fmat_ab')
        fmat_ba_gzip = chkf.create_dataset('fmat_ba_gzip', shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            fmat_ba_gzip[i, :, :] = chkf['fmat_ba'][i, :, :]
        del chkf['fmat_ba']
        chkf.move('fmat_ba_gzip', 'fmat_ba')
        fmat_bb_gzip = chkf.create_dataset('fmat_bb_gzip', shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo), compression="gzip", compression_opts=compress_level)
        for i in range(nmo):
            fmat_bb_gzip[i, :, :] = chkf['fmat_bb'][i, :, :]
        del chkf['fmat_bb']
        chkf.move('fmat_bb_gzip', 'fmat_bb')
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"fmat dataset compression time: {t1 - t0:.2f} seconds")
    return 0

def cdft_create_compress(filename, mpi=False):
    t0 = time.time()
    assert mpi == False
    chkf = h5py.File(filename, 'a')
    natom = chkf['natom'][()]
    nmo = chkf['nmo'][()]
    chkf.create_dataset("cdft_lrf_a", shape=(natom, natom), dtype=np.float64, chunks=(natom, natom), compression="gzip", compression_opts=compress_level)
    chkf.create_dataset("cdft_ff_a", shape=(natom, nmo), dtype=np.float64, chunks=(natom, nmo), compression="gzip", compression_opts=compress_level)
    chkf.create_dataset("cdft_eta_aa", shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), compression="gzip", compression_opts=compress_level)
    if chkf['wfntyp'][()] == b'U':
        chkf.create_dataset("cdft_lrf_b", shape=(natom, natom), dtype=np.float64, chunks=(natom, natom), compression="gzip", compression_opts=compress_level)
        chkf.create_dataset("cdft_ff_b", shape=(natom, nmo), dtype=np.float64, chunks=(natom, nmo), compression="gzip", compression_opts=compress_level)
        chkf.create_dataset("cdft_eta_ab", shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), compression="gzip", compression_opts=compress_level)
        chkf.create_dataset("cdft_eta_ba", shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), compression="gzip", compression_opts=compress_level)
        chkf.create_dataset("cdft_eta_bb", shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), compression="gzip", compression_opts=compress_level)
    chkf.close()
    t1 = time.time()
    if rank == 0:
        print(f"cdft dataset creation time: {t1 - t0:.2f} seconds")
    return 0






