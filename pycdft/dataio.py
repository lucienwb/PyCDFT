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

import time
import h5py
import numpy as np
import helper

MPI, comm, rank, size = helper.get_mpi()


def _refresh_mpi():
    global MPI, comm, rank, size
    MPI, comm, rank, size = helper.get_mpi()
    return rank

# --- compression settings -------------------------------------------------
# Level 1 is the default: on the sparse four-index data it is ~2x faster than
# level 6 while giving a ratio within ~10%; on dense data no level compresses
# usefully at all (ratio ~1.04), so the extra effort is wasted either way.
compress_level = 1
compress_filter = 'gzip'        # 'gzip', 'lzf', or None to disable entirely

def set_compression(level=None, filt='gzip'):
    '''Configure the storage filter used by the *_compress_* functions.'''
    global compress_level, compress_filter
    compress_filter = filt
    if level is not None:
        compress_level = int(level)
    return 0

def _ckw():
    '''Keyword arguments for create_dataset implementing the current filter.'''
    if compress_filter is None:
        return {}
    if compress_filter == 'lzf':
        return {'compression': 'lzf'}
    return {'compression': 'gzip', 'compression_opts': compress_level}

def _skip():
    '''True when compression is disabled: the copy+rename is then pointless.'''
    return compress_filter is None

def reset_output(filename, repack=True):
    '''
    Remove everything this code produces (mat/, cdft/, cub/) so that a run can
    start from scratch on a checkpoint that already contains results. The scf/
    group (reference data written by fileio.wfn_info) and mol (the PySCF
    molecule, needed by lib.chkfile.load_mol) are kept, so genh5 need not be
    repeated.
    '''
    if _refresh_mpi() != 0:
        return 0
    import os
    with h5py.File(filename, 'a') as chkf:
        for grp in ('mat', 'cdft', 'cub'):
            if grp in chkf:
                del chkf[grp]
        chkf.create_group('mat')
        chkf.create_group('cdft')
    if not repack:
        return 0
    tmp = filename + '.repack'
    with h5py.File(filename, 'r') as src, h5py.File(tmp, 'w') as dst:
        for key in src:
            src.copy(key, dst, name=key)
        for k, v in src.attrs.items():
            dst.attrs[k] = v
    os.replace(tmp, filename)   # atomic: the original survives until this point
    return 0

def cleanup_intermediates(filename, repack=True):
    '''
    Delete the four-index intermediates (mat/eri, mat/pqrs_*) once the whole
    evaluation is finished. Nothing reads them after mat_orbs: cdft_kernel
    uses u_*/aom/fukui/eta/fmat and the cube functions use cp_* and cub/.
    '''
    if _refresh_mpi() != 0:
        return 0
    import os
    dead = ('mat/eri', 'mat/pqrs_aa', 'mat/pqrs_ab', 'mat/pqrs_bb')
    with h5py.File(filename, 'a') as chkf:
        for name in dead:
            if name in chkf:
                del chkf[name]
    if not repack:
        return 0
    tmp = filename + '.repack'
    with h5py.File(filename, 'r') as src, h5py.File(tmp, 'w') as dst:
        for key in src:
            src.copy(key, dst, name=key)
        for k, v in src.attrs.items():
            dst.attrs[k] = v
    os.replace(tmp, filename)   # atomic: the original survives until this point
    return 0

def eri_create_raw(filename):
    if _refresh_mpi() != 0:
        return 0
    chkf = h5py.File(filename, 'a')
    nao = chkf['scf/mocoef_a'].shape[0]
    chkf.create_dataset("mat/eri", shape=(nao, nao, nao, nao), dtype=np.float64, chunks=(1, nao, nao, nao))
    chkf.close()
    return 0

def eri_compress_gzip(filename):
    if _refresh_mpi() != 0 or _skip():
        return 0
    chkf = h5py.File(filename, 'a')  
    nao = chkf['scf/mocoef_a'].shape[0]
    eri = chkf["mat/eri"]
    eri_gzip = chkf.create_dataset("mat/eri_gzip", shape=(nao, nao, nao, nao), dtype=np.float64, chunks=(1, nao, nao, nao), **_ckw())
    for i in range(nao):
        eri_gzip[i, :, :, :] = eri[i, :, :, :]
    del chkf["mat/eri"]
    chkf.move("mat/eri_gzip", "mat/eri")
    chkf.close()
    return 0

def pqrs_create_raw(filename):
    if _refresh_mpi() != 0:
        return 0
    chkf = h5py.File(filename, 'a')
    nmo = chkf['scf/nmo'][()]
    chkf.create_dataset("mat/pqrs_aa", shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo, nmo))
    if chkf['scf/wfntyp'][()] == b'U':
        chkf.create_dataset("mat/pqrs_ab", shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo, nmo))
        chkf.create_dataset("mat/pqrs_bb", shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo, nmo))
    chkf.close()
    return 0

def pqrs_compress_gzip(filename):
    if _refresh_mpi() != 0 or _skip():
        return 0
    chkf = h5py.File(filename, 'a')  
    nmo = chkf['scf/nmo'][()]
    pqrs_aa_gzip = chkf.create_dataset('mat/pqrs_aa_gzip', shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo, nmo), **_ckw())
    for i in range(nmo):
        pqrs_aa_gzip[i, :, :, :] = chkf['mat/pqrs_aa'][i, :, :, :]
    del chkf['mat/pqrs_aa']
    chkf.move('mat/pqrs_aa_gzip', 'mat/pqrs_aa')
    if chkf['scf/wfntyp'][()] == b'U':
        pqrs_ab_gzip = chkf.create_dataset('mat/pqrs_ab_gzip', shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo, nmo), **_ckw())
        for i in range(nmo):
            pqrs_ab_gzip[i, :, :, :] = chkf['mat/pqrs_ab'][i, :, :, :]
        del chkf['mat/pqrs_ab']
        chkf.move('mat/pqrs_ab_gzip', 'mat/pqrs_ab')
        pqrs_bb_gzip = chkf.create_dataset('mat/pqrs_bb_gzip', shape=(nmo, nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo, nmo), **_ckw())
        for i in range(nmo):
            pqrs_bb_gzip[i, :, :, :] = chkf['mat/pqrs_bb'][i, :, :, :]
        del chkf['mat/pqrs_bb']
        chkf.move('mat/pqrs_bb_gzip', 'mat/pqrs_bb')
    chkf.close()
    return 0

def mat_cp_create_raw(filename):
    if _refresh_mpi() != 0:
        return 0
    chkf = h5py.File(filename, 'a')
    nocc_a = len(chkf['scf/occ_a'][()])
    nvir_a = len(chkf['scf/vir_a'][()])
    chkf.create_dataset("mat/cp_aa", shape=(nocc_a, nvir_a, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nvir_a, nocc_a, nvir_a))
    if chkf['scf/wfntyp'][()] == b'U':
        nocc_b = len(chkf['scf/occ_b'][()])
        nvir_b = len(chkf['scf/vir_b'][()])
        chkf.create_dataset("mat/cp_ab", shape=(nocc_a, nvir_a, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nvir_a, nocc_b, nvir_b))
        chkf.create_dataset("mat/cp_bb", shape=(nocc_b, nvir_b, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nvir_b, nocc_b, nvir_b))
    chkf.close()
    return 0

def mat_cp_compress_gzip(filename):
    if _refresh_mpi() != 0 or _skip():
        return 0
    chkf = h5py.File(filename, 'a')  
    nocc_a = len(chkf['scf/occ_a'][()])
    nvir_a = len(chkf['scf/vir_a'][()])
    mat_cp_aa_gzip = chkf.create_dataset('mat/cp_aa_gzip', shape=(nocc_a, nvir_a, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nvir_a, nocc_a, nvir_a), **_ckw())
    for i in range(nocc_a):
        mat_cp_aa_gzip[i, :, :, :] = chkf['mat/cp_aa'][i, :, :, :]
    del chkf['mat/cp_aa']
    chkf.move('mat/cp_aa_gzip', 'mat/cp_aa')
    if chkf['scf/wfntyp'][()] == b'U':
        nocc_b = len(chkf['scf/occ_b'][()])
        nvir_b = len(chkf['scf/vir_b'][()])
        mat_cp_ab_gzip = chkf.create_dataset('mat/cp_ab_gzip', shape=(nocc_a, nvir_a, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nvir_a, nocc_b, nvir_b), **_ckw())
        for i in range(nocc_a):
            mat_cp_ab_gzip[i, :, :, :] = chkf['mat/cp_ab'][i, :, :, :]
        del chkf['mat/cp_ab']
        chkf.move('mat/cp_ab_gzip', 'mat/cp_ab')
        mat_cp_bb_gzip = chkf.create_dataset('mat/cp_bb_gzip', shape=(nocc_b, nvir_b, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nvir_b, nocc_b, nvir_b), **_ckw())
        for i in range(nocc_b):
            mat_cp_bb_gzip[i, :, :, :] = chkf['mat/cp_bb'][i, :, :, :]
        del chkf['mat/cp_bb']
        chkf.move('mat/cp_bb_gzip', 'mat/cp_bb')
    chkf.close()
    return 0

def mat_orbs_create_raw(filename):
    if _refresh_mpi() != 0:
        return 0
    chkf = h5py.File(filename, 'a')
    nmo = chkf['scf/nmo'][()]
    nocc_a = len(chkf['scf/occ_a'][()])
    nvir_a = len(chkf['scf/vir_a'][()])
    chkf.create_dataset("mat/fukui_aa", shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a))
    chkf.create_dataset("mat/eta_aa", shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a))
    chkf.create_dataset("mat/eta_4f_aa", shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo))
    chkf.create_dataset("mat/eta_xx_aa", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo))
    if chkf['scf/wfntyp'][()] == b'U':
        nocc_b = len(chkf['scf/occ_b'][()])
        nvir_b = len(chkf['scf/vir_b'][()])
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
    return 0

def mat_orbs_compress_gzip(filename):
    if _refresh_mpi() != 0 or _skip():
        return 0
    chkf = h5py.File(filename, 'a')
    nmo = chkf['scf/nmo'][()]
    nocc_a = len(chkf['scf/occ_a'][()])
    nvir_a = len(chkf['scf/vir_a'][()])
    mat_fukui_aa_gzip = chkf.create_dataset('mat/fukui_aa_gzip', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), **_ckw())
    for i in range(nmo):
        mat_fukui_aa_gzip[i, :, :] = chkf['mat/fukui_aa'][i, :, :]
    del chkf['mat/fukui_aa']
    chkf.move('mat/fukui_aa_gzip', 'mat/fukui_aa')
    mat_eta_aa_gzip = chkf.create_dataset('mat/eta_aa_gzip', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), **_ckw())
    for i in range(nmo):
        mat_eta_aa_gzip[i, :, :] = chkf['mat/eta_aa'][i, :, :]
    del chkf['mat/eta_aa']
    chkf.move('mat/eta_aa_gzip', 'mat/eta_aa')
    mat_eta_4f_aa_gzip = chkf.create_dataset('mat/eta_4f_aa_gzip', shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), **_ckw())
    for i in range(nmo):
        mat_eta_4f_aa_gzip[i, :] = chkf['mat/eta_4f_aa'][i, :]
    del chkf['mat/eta_4f_aa']
    chkf.move('mat/eta_4f_aa_gzip', 'mat/eta_4f_aa')
    mat_eta_xx_aa_gzip = chkf.create_dataset('mat/eta_xx_aa_gzip', shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo), **_ckw())
    for i in range(nmo):
        mat_eta_xx_aa_gzip[i, :, :] = chkf['mat/eta_xx_aa'][i, :, :]
    del chkf['mat/eta_xx_aa']
    chkf.move('mat/eta_xx_aa_gzip', 'mat/eta_xx_aa')
    if chkf['scf/wfntyp'][()] == b'U':
        nocc_b = len(chkf['scf/occ_b'][()])
        nvir_b = len(chkf['scf/vir_b'][()])
        mat_fukui_ab_gzip = chkf.create_dataset('mat/fukui_ab_gzip', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), **_ckw())
        for i in range(nmo):
            mat_fukui_ab_gzip[i, :, :] = chkf['mat/fukui_ab'][i, :, :]
        del chkf['mat/fukui_ab']
        chkf.move('mat/fukui_ab_gzip', 'mat/fukui_ab')
        mat_fukui_ba_gzip = chkf.create_dataset('mat/fukui_ba_gzip', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), **_ckw())
        for i in range(nmo):
            mat_fukui_ba_gzip[i, :, :] = chkf['mat/fukui_ba'][i, :, :]
        del chkf['mat/fukui_ba']
        chkf.move('mat/fukui_ba_gzip', 'mat/fukui_ba')
        mat_fukui_bb_gzip = chkf.create_dataset('mat/fukui_bb_gzip', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), **_ckw())
        for i in range(nmo):
            mat_fukui_bb_gzip[i, :, :] = chkf['mat/fukui_bb'][i, :, :]
        del chkf['mat/fukui_bb']
        chkf.move('mat/fukui_bb_gzip', 'mat/fukui_bb')
        mat_eta_ab_gzip = chkf.create_dataset('mat/eta_ab_gzip', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), **_ckw())
        for i in range(nmo):
            mat_eta_ab_gzip[i, :, :] = chkf['mat/eta_ab'][i, :, :]
        del chkf['mat/eta_ab']
        chkf.move('mat/eta_ab_gzip', 'mat/eta_ab')
        mat_eta_ba_gzip = chkf.create_dataset('mat/eta_ba_gzip', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), **_ckw())
        for i in range(nmo):
            mat_eta_ba_gzip[i, :, :] = chkf['mat/eta_ba'][i, :, :]
        del chkf['mat/eta_ba']
        chkf.move('mat/eta_ba_gzip', 'mat/eta_ba')
        mat_eta_bb_gzip = chkf.create_dataset('mat/eta_bb_gzip', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), **_ckw())
        for i in range(nmo):
            mat_eta_bb_gzip[i, :, :] = chkf['mat/eta_bb'][i, :, :]
        del chkf['mat/eta_bb']
        chkf.move('mat/eta_bb_gzip', 'mat/eta_bb')
        mat_eta_4f_ab_gzip = chkf.create_dataset('mat/eta_4f_ab_gzip', shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), **_ckw())
        for i in range(nmo):
            mat_eta_4f_ab_gzip[i, :] = chkf['mat/eta_4f_ab'][i, :]
        del chkf['mat/eta_4f_ab']
        chkf.move('mat/eta_4f_ab_gzip', 'mat/eta_4f_ab')
        mat_eta_4f_ba_gzip = chkf.create_dataset('mat/eta_4f_ba_gzip', shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), **_ckw())
        for i in range(nmo):
            mat_eta_4f_ba_gzip[i, :] = chkf['mat/eta_4f_ba'][i, :]
        del chkf['mat/eta_4f_ba']
        chkf.move('mat/eta_4f_ba_gzip', 'mat/eta_4f_ba')
        mat_eta_4f_bb_gzip = chkf.create_dataset('mat/eta_4f_bb_gzip', shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), **_ckw())
        for i in range(nmo):
            mat_eta_4f_bb_gzip[i, :] = chkf['mat/eta_4f_bb'][i, :]
        del chkf['mat/eta_4f_bb']
        chkf.move('mat/eta_4f_bb_gzip', 'mat/eta_4f_bb')
        mat_eta_xx_bb_gzip = chkf.create_dataset('mat/eta_xx_bb_gzip', shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo), **_ckw())
        for i in range(nmo):
            mat_eta_xx_bb_gzip[i, :, :] = chkf['mat/eta_xx_bb'][i, :, :]
        del chkf['mat/eta_xx_bb']
        chkf.move('mat/eta_xx_bb_gzip', 'mat/eta_xx_bb')
    chkf.close()
    return 0

def mat_aom_create_raw(filename):
    if _refresh_mpi() != 0:
        return 0
    chkf = h5py.File(filename, 'a')
    natom = chkf['scf/natom'][()]
    nocc_a = len(chkf['scf/occ_a'][()])
    nvir_a = len(chkf['scf/vir_a'][()])
    chkf.create_dataset("mat/aom_a", shape=(natom, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a))
    chkf.create_dataset("mat/ffaom_a", shape=(natom, nocc_a + nvir_a), dtype=np.float64, chunks=(1, nocc_a + nvir_a))
    if chkf['scf/wfntyp'][()] == b'U':
        nocc_b = len(chkf['scf/occ_b'][()])
        nvir_b = len(chkf['scf/vir_b'][()])
        chkf.create_dataset("mat/aom_b", shape=(natom, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b))
        chkf.create_dataset("mat/ffaom_b", shape=(natom, nocc_b + nvir_b), dtype=np.float64, chunks=(1, nocc_b + nvir_b))
    chkf.close()
    return 0

def mat_aom_compress_gzip(filename):
    if _refresh_mpi() != 0 or _skip():
        return 0
    chkf = h5py.File(filename, 'a')
    natom = chkf['scf/natom'][()]
    nocc_a = len(chkf['scf/occ_a'][()])
    nvir_a = len(chkf['scf/vir_a'][()])
    aom_a_gzip = chkf.create_dataset('mat/aom_a_gzip', shape=(natom, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), **_ckw())
    for i in range(natom):
        aom_a_gzip[i, :, :] = chkf['mat/aom_a'][i, :, :]
    del chkf['mat/aom_a']
    chkf.move('mat/aom_a_gzip', 'mat/aom_a')
    ffaom_a_gzip = chkf.create_dataset('mat/ffaom_a_gzip', shape=(natom, nocc_a + nvir_a), dtype=np.float64, chunks=(1, nocc_a + nvir_a), **_ckw())
    for i in range(natom):
        ffaom_a_gzip[i, :] = chkf['mat/ffaom_a'][i, :]
    del chkf['mat/ffaom_a']
    chkf.move('mat/ffaom_a_gzip', 'mat/ffaom_a')
    if chkf['scf/wfntyp'][()] == b'U':
        nocc_b = len(chkf['scf/occ_b'][()])
        nvir_b = len(chkf['scf/vir_b'][()])
        aom_b_gzip = chkf.create_dataset('mat/aom_b_gzip', shape=(natom, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), **_ckw())
        for i in range(natom):
            aom_b_gzip[i, :, :] = chkf['mat/aom_b'][i, :, :]
        del chkf['mat/aom_b']
        chkf.move('mat/aom_b_gzip', 'mat/aom_b')
        ffaom_b_gzip = chkf.create_dataset('mat/ffaom_b_gzip', shape=(natom, nocc_b + nvir_b), dtype=np.float64, chunks=(1, nocc_b + nvir_b), **_ckw())
        for i in range(natom):
            ffaom_b_gzip[i, :] = chkf['mat/ffaom_b'][i, :]
        del chkf['mat/ffaom_b']
        chkf.move('mat/ffaom_b_gzip', 'mat/ffaom_b')
    chkf.close()
    t1 = time.time()
    return 0

def mat_u_create_raw(filename):
    if _refresh_mpi() != 0:
        return 0
    chkf = h5py.File(filename, 'a')
    natom = chkf['scf/natom'][()]
    nmo = chkf['scf/nmo'][()]
    nocc_a = len(chkf['scf/occ_a'][()])
    nvir_a = len(chkf['scf/vir_a'][()])
    chkf.create_dataset("mat/u_ms_a", shape=(natom, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a))
    chkf.create_dataset("mat/u_mk_aa", shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a))
    if chkf['scf/wfntyp'][()] == b'U':
        nocc_b = len(chkf['scf/occ_b'][()])
        nvir_b = len(chkf['scf/vir_b'][()])
        chkf.create_dataset("mat/u_ms_b", shape=(natom, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b))
        chkf.create_dataset("mat/u_mk_ab", shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b))
        chkf.create_dataset("mat/u_mk_ba", shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a))
        chkf.create_dataset("mat/u_mk_bb", shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b))
    chkf.close()
    return 0

def mat_u_compress_gzip(filename):
    if _refresh_mpi() != 0 or _skip():
        return 0
    chkf = h5py.File(filename, 'a')  
    natom = chkf['scf/natom'][()]
    nmo = chkf['scf/nmo'][()]
    nocc_a = len(chkf['scf/occ_a'][()])
    nvir_a = len(chkf['scf/vir_a'][()])
    mat_u_ms_a_gzip = chkf.create_dataset('mat/u_ms_a_gzip', shape=(natom, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), **_ckw())
    for i in range(natom):
        mat_u_ms_a_gzip[i, :, :] = chkf['mat/u_ms_a'][i, :, :]
    del chkf['mat/u_ms_a']
    chkf.move('mat/u_ms_a_gzip', 'mat/u_ms_a')
    mat_u_mk_aa_gzip = chkf.create_dataset('mat/u_mk_aa_gzip', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), **_ckw())
    for i in range(nmo):
        mat_u_mk_aa_gzip[i, :, :] = chkf['mat/u_mk_aa'][i, :, :]
    del chkf['mat/u_mk_aa']
    chkf.move('mat/u_mk_aa_gzip', 'mat/u_mk_aa')
    if chkf['scf/wfntyp'][()] == b'U':
        nocc_b = len(chkf['scf/occ_b'][()])
        nvir_b = len(chkf['scf/vir_b'][()])
        mat_u_ms_b_gzip = chkf.create_dataset('mat/u_ms_b_gzip', shape=(natom, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), **_ckw())
        for i in range(natom):
            mat_u_ms_b_gzip[i, :, :] = chkf['mat/u_ms_b'][i, :, :]
        del chkf['mat/u_ms_b']
        chkf.move('mat/u_ms_b_gzip', 'mat/u_ms_b')
        mat_u_mk_ab_gzip = chkf.create_dataset('mat/u_mk_ab_gzip', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), **_ckw())
        for i in range(nmo):
            mat_u_mk_ab_gzip[i, :, :] = chkf['mat/u_mk_ab'][i, :, :]
        del chkf['mat/u_mk_ab']
        chkf.move('mat/u_mk_ab_gzip', 'mat/u_mk_ab')
        mat_u_mk_ba_gzip = chkf.create_dataset('mat/u_mk_ba_gzip', shape=(nmo, nocc_a, nvir_a), dtype=np.float64, chunks=(1, nocc_a, nvir_a), **_ckw())
        for i in range(nmo):
            mat_u_mk_ba_gzip[i, :, :] = chkf['mat/u_mk_ba'][i, :, :]
        del chkf['mat/u_mk_ba']
        chkf.move('mat/u_mk_ba_gzip', 'mat/u_mk_ba')
        mat_u_mk_bb_gzip = chkf.create_dataset('mat/u_mk_bb_gzip', shape=(nmo, nocc_b, nvir_b), dtype=np.float64, chunks=(1, nocc_b, nvir_b), **_ckw())
        for i in range(nmo):
            mat_u_mk_bb_gzip[i, :, :] = chkf['mat/u_mk_bb'][i, :, :]
        del chkf['mat/u_mk_bb']
        chkf.move('mat/u_mk_bb_gzip', 'mat/u_mk_bb')
    chkf.close()
    return 0
    
def fmat_create_raw(filename):
    if _refresh_mpi() != 0:
        return 0
    chkf = h5py.File(filename, 'a')
    nmo = chkf['scf/nmo'][()]
    chkf.create_dataset("mat/fmat_aa", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo))
    if chkf['scf/wfntyp'][()] == b'U':
        chkf.create_dataset("mat/fmat_ab", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo))
        chkf.create_dataset("mat/fmat_ba", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo))
        chkf.create_dataset("mat/fmat_bb", shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo))
    chkf.close()
    return 0

def fmat_compress_gzip(filename):
    if _refresh_mpi() != 0 or _skip():
        return 0
    chkf = h5py.File(filename, 'a')  
    nmo = chkf['scf/nmo'][()]
    fmat_aa_gzip = chkf.create_dataset('mat/fmat_aa_gzip', shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo), **_ckw())
    for i in range(nmo):
        fmat_aa_gzip[i, :, :] = chkf['mat/fmat_aa'][i, :, :]
    del chkf['mat/fmat_aa']
    chkf.move('mat/fmat_aa_gzip', 'mat/fmat_aa')
    if chkf['scf/wfntyp'][()] == b'U':
        fmat_ab_gzip = chkf.create_dataset('mat/fmat_ab_gzip', shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo), **_ckw())
        for i in range(nmo):
            fmat_ab_gzip[i, :, :] = chkf['mat/fmat_ab'][i, :, :]
        del chkf['mat/fmat_ab']
        chkf.move('mat/fmat_ab_gzip', 'mat/fmat_ab')
        fmat_ba_gzip = chkf.create_dataset('mat/fmat_ba_gzip', shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo), **_ckw())
        for i in range(nmo):
            fmat_ba_gzip[i, :, :] = chkf['mat/fmat_ba'][i, :, :]
        del chkf['mat/fmat_ba']
        chkf.move('mat/fmat_ba_gzip', 'mat/fmat_ba')
        fmat_bb_gzip = chkf.create_dataset('mat/fmat_bb_gzip', shape=(nmo, nmo, nmo), dtype=np.float64, chunks=(1, nmo, nmo), **_ckw())
        for i in range(nmo):
            fmat_bb_gzip[i, :, :] = chkf['mat/fmat_bb'][i, :, :]
        del chkf['mat/fmat_bb']
        chkf.move('mat/fmat_bb_gzip', 'mat/fmat_bb')
    chkf.close()
    return 0

def cdft_create_compress(filename):
    if _refresh_mpi() != 0:
        return 0
    chkf = h5py.File(filename, 'a')
    natom = chkf['scf/natom'][()]
    nmo = chkf['scf/nmo'][()]
    chkf.create_dataset("cdft/lrf_a", shape=(natom, natom), dtype=np.float64, chunks=(natom, natom), **_ckw())
    chkf.create_dataset("cdft/ff_a", shape=(natom, nmo), dtype=np.float64, chunks=(natom, nmo), **_ckw())
    chkf.create_dataset("cdft/eta_aa", shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), **_ckw())
    if chkf['scf/wfntyp'][()] == b'U':
        chkf.create_dataset("cdft/lrf_b", shape=(natom, natom), dtype=np.float64, chunks=(natom, natom), **_ckw())
        chkf.create_dataset("cdft/ff_b", shape=(natom, nmo), dtype=np.float64, chunks=(natom, nmo), **_ckw())
        chkf.create_dataset("cdft/eta_ab", shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), **_ckw())
        chkf.create_dataset("cdft/eta_ba", shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), **_ckw())
        chkf.create_dataset("cdft/eta_bb", shape=(nmo, nmo), dtype=np.float64, chunks=(nmo, nmo), **_ckw())
    chkf.close()
    return 0

def cdmft_create_raw_all(filename, need_eri_pqrs=True):
    if _refresh_mpi() != 0:
        return 0
    if need_eri_pqrs:
        # with the PySCF ao2mo path there is no AO eri dataset at all and the
        # pqrs datasets are created by ao2mo.kernel itself
        eri_create_raw(filename)
        pqrs_create_raw(filename)
    mat_cp_create_raw(filename)
    mat_orbs_create_raw(filename)
    mat_aom_create_raw(filename)
    mat_u_create_raw(filename)
    fmat_create_raw(filename)
    return 0




