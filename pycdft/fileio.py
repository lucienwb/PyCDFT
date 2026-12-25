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
import numpy as np
from pyscf import dft, lib
import helper
import aim

def wfn_info(filename, mf, dfa, part, store_aoval='auto', aoval_max_mb=512, fxc_level='lda'):

    wfntyp = helper.check_wfn_type(mf)
    if wfntyp == 'R':
        moene_a = mf.mo_energy
        moene_b = None
        mocoef_a = mf.mo_coeff
        mocoef_b = None
        moocc_a = mf.mo_occ
        moocc_b = None
        occ_a = np.where(moocc_a == 2.0)[0]
        vir_a = np.where(moocc_a == 0.0)[0]
        occ_b = vir_b = None
        degmo_a = helper.get_degeneracy(moene_a)
        fxc = helper.eval_fxc(mf, dfa[0], dfa[1], dfa[2], spin="unpolarized", fxc_level=fxc_level)
    elif wfntyp == 'U':
        moene_a, moene_b = mf.mo_energy
        mocoef_a, mocoef_b = mf.mo_coeff
        moocc_a, moocc_b = mf.mo_occ
        occ_a = np.where(moocc_a == 1.0)[0]
        vir_a = np.where(moocc_a == 0.0)[0]
        occ_b = np.where(moocc_b == 1.0)[0]
        vir_b = np.where(moocc_b == 0.0)[0]
        degmo_a = helper.get_degeneracy(moene_a)
        degmo_b = helper.get_degeneracy(moene_b)
        fxc = helper.eval_fxc(mf, dfa[0], dfa[1], dfa[2], spin="polarized", fxc_level=fxc_level)
    elif wfntyp == 'RO':
        raise NotImplementedError("CDFT evaluation for RO wavefunction not implemented")
    else:
        raise TypeError("Unknown wavefunction type")
    coords = mf.grids.coords
    weights = mf.grids.weights
    aoval_mb = coords.shape[0] * mf.mol.nao_nr() * 8.0 / (1024.0 ** 2)
    keep_aoval = (store_aoval is True) or (store_aoval == 'auto' and aoval_mb <= aoval_max_mb)
    aoval = dft.numint.eval_ao(mf.mol, coords) if keep_aoval else None
    wgt = aim.get_aimweights(mf, part)
    natom = mf.mol.natm
    qa = aim.get_aimcharges(mf, coords, weights, wgt)
    for i in range(natom):
        print("Atom {} charge is {}".format(i, qa[i]))
    nmo = len(moene_a)

    lib.chkfile.save_mol(mf.mol, filename)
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
    if aoval is not None:
        chkf.create_dataset("scf/aoval", data=aoval, dtype=np.float64)
    chkf.create_dataset("scf/coords", data=coords, dtype=np.float64)
    chkf.create_dataset("scf/weights", data=weights, dtype=np.float64)
    chkf.create_dataset("scf/wgt", data=wgt, dtype=np.float64)
    chkf.create_dataset("scf/charges", data=qa, dtype=np.float64)
    chkf.create_dataset("scf/mocoef_a", data=mocoef_a, dtype=np.float64)
    chkf.create_dataset("scf/moene_a", data=moene_a, dtype=np.float64)
    chkf.create_dataset("scf/moocc_a", data=moocc_a, dtype=np.float64)
    chkf.create_dataset("scf/occ_a", data=occ_a, dtype=np.int32)
    chkf.create_dataset("scf/vir_a", data=vir_a, dtype=np.int32)
    chkf.create_dataset("scf/nmo", data=nmo, dtype=np.int32)
    chkf.create_dataset("scf/degmo_a", data=degmo_a, dtype=np.int32)
    chkf.create_dataset("scf/dfa_xc", data=dfa[0] if dfa[1] is None else dfa[:2], dtype=str_dtype)
    chkf.create_dataset("scf/dfa_type", data=dfa[2], dtype=str_dtype)
    chkf.create_dataset("scf/dfa_xx", data=dfa[3], dtype=np.float64)
    chkf.create_dataset("scf/dfa_fxc", data=fxc, dtype=np.float64)
    chkf.create_dataset("scf/dfa_fxc_level", data=str(fxc_level).strip().lower(), dtype=str_dtype)
    
    if occ_b is not None and vir_b is not None:
        chkf.create_dataset("scf/mocoef_b", data=mocoef_b, dtype=np.float64)
        chkf.create_dataset("scf/moene_b", data=moene_b, dtype=np.float64)
        chkf.create_dataset("scf/moocc_b", data=moocc_b, dtype=np.float64)
        chkf.create_dataset("scf/occ_b", data=occ_b, dtype=np.int32)
        chkf.create_dataset("scf/vir_b", data=vir_b, dtype=np.int32)
        chkf.create_dataset("scf/degmo_b", data=degmo_b, dtype=np.int32)

    chkf.close()
    return 0

def read_mo_energy(fchname):
    '''
    Read molecular orbital energies from a formatted checkpoint file.
    '''
    f = open(fchname, "r")
    contents = f.readlines()
    f.close()

    for i, line in enumerate(contents):
        if line.startswith('Multiplicity'):
            multi_line = i
            break
    wfn = contents[1][10:12]
    multi = int(contents[multi_line].split()[2])

    if wfn[0] == 'U':
        wfntyp = 'U'
        match_a = "Alpha Orbital Energies"
        match_b = "Beta Orbital Energies"
    elif wfn == 'RO' and multi != 0:
        wfntyp = 'RO'
        match_a = "Alpha Orbital Energies"
        match_b = None
    else:
        wfntyp = 'R'
        match_a = "Alpha Orbital Energies"
        match_b = None

    # find the line number of the energy block
    for i, line in enumerate(contents):
        if line.startswith(match_a):
            energy_line = i
            break

    # create MO energy array
    nmo = int(contents[energy_line].strip().split()[5])
    mo_energy_a = np.zeros(nmo)
    # assign the MO energies
    for i in range(0, (nmo + 4) // 5):
        tmp = contents[energy_line + 1 + i].strip().split()
        for x in range(5):
            if i * 5 + x >= nmo:
                break
            mo_energy_a[i * 5 + x] = float(tmp[x])
    mo_energy = mo_energy_a

    if wfntyp == 'U':
        # find the line number of the energy block
        for i, line in enumerate(contents):
            if line.startswith(match_b):
                energy_line = i
                break

        # create MO energy array
        nmo = int(contents[energy_line].strip().split()[5])
        mo_energy_b = np.zeros(nmo)
        # assign the MO energies
        for i in range(0, (nmo + 4) // 5):
            tmp = contents[energy_line + 1 + i].strip().split()
            for x in range(5):
                if i * 5 + x >= nmo:
                    break
                mo_energy_b[i * 5 + x] = float(tmp[x])
        mo_energy = (mo_energy_a, mo_energy_b)
    return mo_energy

def h5size_mat(h5name):

    with h5py.File(h5name, "r") as f:
        sizes = {}

        for name, ds in f["mat"].items():
            if isinstance(ds, h5py.Dataset):
                sizes[name] = ds.id.get_storage_size()

        total = sum(sizes.values())

        print(f"Total storage: {total:,} bytes\n")

        for name, size in sorted(sizes.items(), key=lambda x: x[1], reverse=True):
            pct = 100 * size / total if total > 0 else 0
            print(f"{name:30s} {size:12,d} bytes  ({pct:6.2f}%)")


def file_reduction(h5name, cp=False):
    '''
    Reduces the size of the h5 file by deleting unnecessary matrices.
    '''
    chkf = h5py.File(h5name, "r+")

    if 'mat/eri' in chkf:
        del chkf['mat/eri']

    if 'mat/pqrs_aa' in chkf:
        del chkf['mat/pqrs_aa']
    if 'mat/pqrs_ab' in chkf:
        del chkf['mat/pqrs_ab']
    if 'mat/pqrs_bb' in chkf:
        del chkf['mat/pqrs_bb']

    if cp is True:
        if 'mat/cp_aa' in chkf:
            del chkf['mat/cp_aa']
        if 'mat/cp_ab' in chkf:
            del chkf['mat/cp_ab']
        if 'mat/cp_bb' in chkf:
            del chkf['mat/cp_bb']

    chkf.close()
    return 0


#############################
#### Cube file functions ####
#############################

def create_voxel_from_molecule(list_pos,grid_points,delta=5):
    """
    create_voxel_from_molecule(list_pos, grid_points, delta=5)

    Build the cube box enclosing a set of atomic centres.

    ALL LENGTHS ARE IN BOHR.  PySCF's mol.atom_coords() returns Bohr and the
    cube format expects Bohr when the atom count on line 3 is positive (which
    is what write_cube emits), so no conversion happens anywhere in this
    module.  delta = 5 is therefore ~2.6 Angstrom of padding.

    Parameters
    ----------
        list_pos : (natom, 3) array
            atomic centres, in Bohr
        grid_points : sequence of 3 int
            number of points along x, y, z
        delta : float, optional
            padding added on every side of the bounding box of the centres

    Returns
    -------
        voxel_origin : list of 3
            the origin of the voxel
        voxel_matrix : 2d list
            the step vectors of the voxel (diagonal: axis-aligned grid)
    """

    nx,ny,nz = grid_points
    if min(nx, ny, nz) < 1:
        raise ValueError(f"grid_points must all be >= 1, got {tuple(grid_points)}")
    list_pos = np.asarray(list_pos, dtype=float)
    xmin,ymin,zmin = np.min(list_pos,axis=(0))
    xmax,ymax,zmax = np.max(list_pos,axis=(0))

    voxel_origin = [xmin-delta,ymin-delta,zmin-delta]

    x_step = (xmax - xmin + 2*delta)/nx
    y_step = (ymax - ymin + 2*delta)/ny
    z_step = (zmax - zmin + 2*delta)/nz

    voxel_matrix = [[x_step,0,0],[0,y_step,0],[0,0,z_step]]

    # A zero step collapses the box in one direction and produces a cube file
    # every viewer will mis-render.  It happens for a planar or linear molecule
    # combined with delta=0, which is easy to do by accident.
    if min(x_step, y_step, z_step) <= 0.0:
        raise ValueError(
            f"degenerate voxel: steps = ({x_step:g}, {y_step:g}, {z_step:g}). "
            f"The molecule has zero extent along at least one axis and "
            f"delta={delta}; use delta > 0."
        )

    return voxel_origin,voxel_matrix


def create_coordinates_from_voxel(grid_points,voxel_origin,voxel_matrix):
    """
    create_coordinates_from_voxel(grid_points,voxel_origin,voxel_matrix)

    Creates coordinates from a voxel

    Parameters
    ----------
        grid_points : list of 3
        voxel_origin : list of 3
        voxel_matrix : 2d list

    Return
    ------
        r : (3, nx, ny, nz) ndarray, r[:, i, j, k] = origin + (i,j,k) * step

    NOTE ON ORDERING -- do not change.  Ravelling this array in C order makes
    z the fastest index, then y, then x, which is exactly the order the cube
    format stores values in.  gen_cube() ravels it and cube_file() reshapes
    the values back with the same convention, so the two must stay in step.
    endpoint=False is also deliberate: point i sits at origin + i*step for
    i = 0 .. n-1, which is the cube convention.
    """

    nx,ny,nz = grid_points

    voxel_end = [0,0,0]

    voxel_end[0] = voxel_origin[0] + voxel_matrix[0][0]*nx
    voxel_end[1] = voxel_origin[1] + voxel_matrix[1][1]*ny
    voxel_end[2] = voxel_origin[2] + voxel_matrix[2][2]*nz


    x = np.linspace(voxel_origin[0],voxel_end[0],nx,endpoint=False)
    y = np.linspace(voxel_origin[1],voxel_end[1],ny,endpoint=False)
    z = np.linspace(voxel_origin[2],voxel_end[2],nz,endpoint=False)

    r = x.reshape((1,nx,1,1))*np.array([1.,0,0]).reshape((3,1,1,1)) + \
        y.reshape((1,1,ny,1))*np.array([0,1.,0]).reshape((3,1,1,1)) + \
        z.reshape((1,1,1,nz))*np.array([0,0,1.]).reshape((3,1,1,1))

    return r

def extract_atom(mol):
    """(nuclear charges, coordinates in Bohr) for the atoms of a PySCF Mole."""
    Names = mol.atom_charges()
    Pos = mol.atom_coords()
    return Names, Pos


# Cube-format field widths (Gaussian convention).  Fixed-width formatting
# replaces the previous hand-computed padding, which derived the number of
# spaces from len(str(abs(int(value)))).  That produced a NEGATIVE repeat
# count once |value| >= 10000 -- Python silently yields an empty string, so
# two numbers ran together with no separator and the file became unreadable
# with no error raised.  It also made the column width depend on the sign and
# magnitude of each value.  These formats are unconditional and self-padding.
_CUBE_INT = "{:5d}"
_CUBE_FLT = "{:12.6f}"
_CUBE_SCI = "{:13.5E}"

def _sep(text):
    """
    Guarantee at least one space in front of a formatted number.

    A fixed width alone is not enough: {:12.6f} needs 13 characters for
    -10000.500000, so the field silently overflows and the value welds itself
    onto the previous column, leaving a line that reads as three fields where
    four are expected.  Cube readers are free-format (whitespace separated),
    so one extra space is harmless while a missing one is fatal.  For every
    ordinary molecular coordinate the format already supplies the space and
    this returns the string untouched.
    """
    return text if text.startswith(" ") else " " + text

def _write_vector_for_cube(file,vector):
    """Write a 3-vector as fixed-width floats (no newline)."""
    file.write("".join(_sep(_CUBE_FLT.format(float(elem))) for elem in vector))

def _write_data_for_cube(file,vector):
    """Write volumetric values as fixed-width scientific numbers (no newline)."""
    file.write("".join(_sep(_CUBE_SCI.format(float(elem))) for elem in vector))



def write_cube(file_name,cube,Names,list_pos,voxel_matrix,voxel_origin,grid_points,description="cube"):
    """
    write_cube(file_name, cube, Names, list_pos, voxel_matrix, voxel_origin,
               grid_points, description="cube")

    Write a Gaussian cube file.  Readable by VMD, GaussView, Avogadro, ...

    Parameters
    ----------
        file_name : str
            path of the cube file to write
        cube : (nx, ny, nz) ndarray
            the volumetric data
        Names : (natom,) int array
            nuclear charges
        list_pos : (natom, 3) array
            atomic centres, in Bohr
        voxel_matrix : 2d list
            step vectors, from create_voxel_from_molecule
        voxel_origin : list of 3
            box origin, in Bohr
        grid_points : sequence of 3 int
            points along x, y, z
        description : str
            second comment line of the cube file

    Returns
    -------
        None
            The cube file is written

    Lengths are written in BOHR, signalled by the POSITIVE atom count on the
    third line.  Values are written six per line with z varying fastest, as
    the format requires.
    """

    cube = np.asarray(cube)
    if cube.shape != tuple(grid_points):
        raise ValueError(
            f"cube has shape {cube.shape} but grid_points is "
            f"{tuple(grid_points)}; they must agree."
        )
    if len(Names) != len(list_pos):
        raise ValueError(
            f"{len(Names)} nuclear charges but {len(list_pos)} positions."
        )

    with open(file_name,"w") as file:
        file.write("Cube file generated by PyCDFT\n")
        file.write(description+"\n")

        # Line 3: atom count (positive => coordinates in Bohr) and box origin
        file.write(_CUBE_INT.format(len(Names)))
        _write_vector_for_cube(file,voxel_origin)
        file.write("\n")

        # Lines 4-6: number of points and step vector along each axis
        for axis in range(3):
            file.write(_CUBE_INT.format(int(grid_points[axis])))
            _write_vector_for_cube(file,voxel_matrix[axis])
            file.write("\n")

        # Atom block: nuclear charge, formal charge column, then position.
        for atom_name,atom_pos in zip(Names,list_pos):
            file.write(_CUBE_INT.format(int(atom_name)))
            file.write(_CUBE_FLT.format(float(atom_name)))
            _write_vector_for_cube(file,atom_pos)
            file.write("\n")

        # Volumetric data: six values per line, one block per (x, y) column
        for vec_x in cube:
            for vec_y in vec_x:
                for count in range(0, len(vec_y), 6):
                    _write_data_for_cube(file,vec_y[count:count+6])
                    file.write('\n')

def gen_cube(mol, grid_point=(50,50,50), delta=5):
    """
    Cartesian grid points enclosing `mol`, as an (npoints, 3) array in Bohr.

    Evaluate any real-space quantity on these points, in this order, and the
    resulting flat array can be handed straight to cube_file().  The ordering
    (z fastest) is the cube-file convention -- see create_coordinates_from_voxel.
    """
    names, list_pos = extract_atom(mol)
    voxel_origin, voxel_matrix = create_voxel_from_molecule(list_pos, grid_point, delta=delta)
    xyz = create_coordinates_from_voxel(grid_point, voxel_origin, voxel_matrix)
    return np.array([xyz[0].ravel(), xyz[1].ravel(), xyz[2].ravel()]).T

def cube_file(mol, filename, funcval, grid_point=(50,50,50), delta=5):
    """
    Write `funcval` -- values on the grid from gen_cube() -- as a cube file.

    `grid_point` and `delta` MUST match the gen_cube() call that produced the
    points the values were evaluated on, otherwise the box in the file will
    not correspond to the data.
    """
    funcval = np.asarray(funcval)
    npts = int(np.prod(grid_point))
    if funcval.size != npts:
        raise ValueError(
            f"funcval has {funcval.size} values but grid_point "
            f"{tuple(grid_point)} needs {npts}. Use the same grid_point and "
            f"delta here as in the gen_cube() call that made the points."
        )
    names, list_pos = extract_atom(mol)
    voxel_origin, voxel_matrix = create_voxel_from_molecule(list_pos, grid_point, delta=delta)
    write_cube(filename, funcval.reshape(grid_point), names, list_pos, voxel_matrix, voxel_origin, grid_point, description="function value")

##############################
##### CDFT cub functions #####
##############################

def fukui_cube_file(chkname, window=3, grid_point=(50,50,50), delta=5):
    mol = lib.chkfile.load_mol(chkname)
    cubegrid = gen_cube(mol, grid_point=grid_point, delta=delta)
    chkf = h5py.File(chkname, 'r')

    if chkf['scf/wfntyp'][()] == b'R':
        occ_a = chkf['scf/occ_a'][()]
        vir_a = chkf['scf/vir_a'][()]
        mocoef = chkf['scf/mocoef_a'][:, :]
        u_mk = chkf['mat/u_mk_aa'][:, :, :]
        aoval = dft.numint.eval_ao(mol, cubegrid)
        moval = np.dot(aoval, mocoef)
        orbprod = np.einsum('pi,pj->pij', moval[:, occ_a], moval[:, vir_a])
        orbsqur = moval**2
        fukui_a = orbsqur - np.einsum('pij, kij->kp', u_mk, orbprod)

        # write cube files
        count = 0
        for i in reversed(occ_a):
            print("occ:", i)
            cube_file(mol, 'fukui_a_'+str(i)+'.cub', fukui_a[:, i], grid_point=grid_point, delta=delta)
            count += 1
            if count > window:
                break
        count = 0
        for i in vir_a:
            print("vir:", i)
            cube_file(mol, 'fukui_a_'+str(i)+'.cub', fukui_a[:, i], grid_point=grid_point, delta=delta)
            count += 1
            if count > window:
                break

    if chkf['scf/wfntyp'][()] == b'U':
        occ_a = chkf['scf/occ_a'][()]
        vir_a = chkf['scf/vir_a'][()]
        occ_b = chkf['scf/occ_b'][()]
        vir_b = chkf['scf/vir_b'][()]
        aoval = dft.numint.eval_ao(mol, cubegrid)

        # alpha fukui function
        mocoef = chkf['scf/mocoef_a'][:, :]
        moval = np.dot(aoval, mocoef)
        orbsqur = moval**2

        u_mk = chkf['mat/u_mk_aa'][:, :, :]
        orbprod = np.einsum('pi,pj->pij', moval[:, occ_a], moval[:, vir_a])
        fukui_a = orbsqur - np.einsum('pij, kij->kp', u_mk, orbprod)

        u_mk = chkf['mat/u_mk_ab'][:, :, :]
        mocoef = chkf['scf/mocoef_b'][:, :]
        moval = np.dot(aoval, mocoef)
        orbprod = np.einsum('pi,pj->pij', moval[:, occ_b], moval[:, vir_b])
        fukui_a -= np.einsum('pij, kij->kp', u_mk, orbprod)

        # beta fukui function
        mocoef = chkf['scf/mocoef_b'][:, :]
        moval = np.dot(aoval, mocoef)
        orbsqur = moval**2

        u_mk = chkf['mat/u_mk_bb'][:, :, :]
        orbprod = np.einsum('pi,pj->pij', moval[:, occ_b], moval[:, vir_b])
        fukui_b = orbsqur - np.einsum('pij, kij->kp', u_mk, orbprod)

        u_mk = chkf['mat/u_mk_ba'][:, :, :]
        mocoef = chkf['scf/mocoef_a'][:, :]
        moval = np.dot(aoval, mocoef)
        orbprod = np.einsum('pi,pj->pij', moval[:, occ_a], moval[:, vir_a])
        fukui_b -= np.einsum('pij, kij->kp', u_mk, orbprod)

        # write cube files
        count = 0
        for i in reversed(occ_a):
            cube_file(mol, 'fukui_a_'+str(i)+'.cub', fukui_a[:, i], grid_point=grid_point, delta=delta)
            count += 1
            if count > window:
                break
        count = 0
        for i in vir_a:
            cube_file(mol, 'fukui_a_'+str(i)+'.cub', fukui_a[:, i], grid_point=grid_point, delta=delta)
            count += 1
            if count > window:
                break
        count = 0
        for i in reversed(occ_b):
            cube_file(mol, 'fukui_b_'+str(i)+'.cub', fukui_b[:, i], grid_point=grid_point, delta=delta)
            count += 1
            if count > window:
                break
        count = 0
        for i in vir_b:
            cube_file(mol, 'fukui_b_'+str(i)+'.cub', fukui_b[:, i], grid_point=grid_point, delta=delta)
            count += 1
            if count > window:
                break
    chkf.close()
    return 0

def lrf_pc_cube_file(filename, atomlist, grid_point=(50,50,50), delta=5):
    '''
    Partial condensed linear response function
    '''
    mol = lib.chkfile.load_mol(filename)
    cubegrid = gen_cube(mol, grid_point=grid_point, delta=delta)

    chkf = h5py.File(filename, 'r')

    if chkf['scf/wfntyp'][()] == b'R':
        occ_a = chkf['scf/occ_a'][()]
        vir_a = chkf['scf/vir_a'][()]
        uu = chkf['mat/u_ms_a'][:]
        mocoef = chkf['scf/mocoef_a'][:, :]
        moval = dft.numint.eval_ao(mol, cubegrid)
        moval = np.dot(moval, mocoef)
        orbprod = np.einsum('pi,pj->pij', moval[:, occ_a], moval[:, vir_a])
        lrf_a = -4 * np.einsum('pij,qij->pq', uu, orbprod)
        # write cube files
        for atm in atomlist:
            cube_file(mol, 'lrf_pc_a_'+str(atm)+'.cub', lrf_a[atm], grid_point=grid_point, delta=delta)
    
    if chkf['scf/wfntyp'][()] == b'U':
        occ_a = chkf['scf/occ_a'][()]
        vir_a = chkf['scf/vir_a'][()]
        occ_b = chkf['scf/occ_b'][()]
        vir_b = chkf['scf/vir_b'][()]
        # alpha lrf
        uu = chkf['mat/u_ms_a'][:]
        mocoef = chkf['scf/mocoef_a'][:, :]
        moval = dft.numint.eval_ao(mol, cubegrid)
        moval = np.dot(moval, mocoef)
        orbprod = np.einsum('pi,pj->pij', moval[:, occ_a], moval[:, vir_a])
        lrf_a = -2 * np.einsum('pij,qij->pq', uu, orbprod)
        # beta lrf
        uu = chkf['mat/u_ms_b'][:]
        mocoef = chkf['scf/mocoef_b'][:, :]
        moval = dft.numint.eval_ao(mol, cubegrid)
        moval = np.dot(moval, mocoef)
        orbprod = np.einsum('pi,pj->pij', moval[:, occ_b], moval[:, vir_b])
        lrf_b = -2 * np.einsum('pij,qij->pq', uu, orbprod)
        # write cube files
        for atm in atomlist:
            cube_file(mol, 'lrf_pc_a_'+str(atm)+'.cub', lrf_a[atm], grid_point=grid_point, delta=delta)
            cube_file(mol, 'lrf_pc_b_'+str(atm)+'.cub', lrf_b[atm], grid_point=grid_point, delta=delta)
    chkf.close()
    return 0

def lrf_fp_cube_file(filename, position, grid_point=(50,50,50), delta=5):
    '''
    Fixed point linear response function
    position (Bohr)
    '''
    position = position.reshape(1, 3)
    mol = lib.chkfile.load_mol(filename)
    # cubegrid = gen_cube(mol, grid_point=grid_point, delta=delta)

    chkf = h5py.File(filename, 'r')
    if 'cub' not in chkf or 'u_ms_a' not in chkf['cub']:
        chkf.close()
        raise RuntimeError(
            "No grid U matrices found in the checkpoint (cub/ group is "
            "missing). Run acdft.cub_u_ms_pure (closed shell) or "
            "acdft.cub_u_ms_mix (open shell) on the target grid first.")
    if chkf['scf/wfntyp'][()] == b'R':
        occ_a = chkf['scf/occ_a'][()]
        vir_a = chkf['scf/vir_a'][()]
        u_ms_cub_a = chkf['cub/u_ms_a'][:, :, :]
        mocoef_a = chkf['scf/mocoef_a'][:, :]

        moval = dft.numint.eval_ao(mol, position)
        moval = np.dot(moval, mocoef_a)
        orbprod = np.einsum('pi,pj->pij', moval[:, occ_a], moval[:, vir_a])
        lrf_a = -4 * np.einsum('pjb,qjb->pq', u_ms_cub_a, orbprod)
        lrf_b = None

        cube_file(mol, 'lrf_fc_a.cub', lrf_a.ravel(), grid_point=grid_point, delta=delta)

    if chkf['scf/wfntyp'][()] == b'U':
        
        occ_a = chkf['scf/occ_a'][()]
        vir_a = chkf['scf/vir_a'][()]
        occ_b = chkf['scf/occ_b'][()]
        vir_b = chkf['scf/vir_b'][()]
        u_ms_cub_a = chkf['cub/u_ms_a'][:, :, :]
        u_ms_cub_b = chkf['cub/u_ms_b'][:, :, :]
        mocoef_a = chkf['scf/mocoef_a'][:, :]
        mocoef_b = chkf['scf/mocoef_b'][:, :]

        # alpha
        moval = dft.numint.eval_ao(mol, position)
        moval = np.dot(moval, mocoef_a)
        orbprod = np.einsum('pi,pj->pij', moval[:, occ_a], moval[:, vir_a])
        lrf_a = -2 * np.einsum('pjb,qjb->pq', u_ms_cub_a, orbprod)

        # beta
        moval = dft.numint.eval_ao(mol, position)
        moval = np.dot(moval, mocoef_b)
        orbprod = np.einsum('pi,pj->pij', moval[:, occ_b], moval[:, vir_b])
        lrf_b = -2 * np.einsum('pjb,qjb->pq', u_ms_cub_b, orbprod)

        cube_file(mol, 'lrf_fc_a.cub', lrf_a.ravel(), grid_point=grid_point, delta=delta)
        cube_file(mol, 'lrf_fc_b.cub', lrf_b.ravel(), grid_point=grid_point, delta=delta)
    chkf.close()
    return lrf_a, lrf_b

def lrf_rr(filename, grids):
    r'''
    \chi (r, r') linear response function
    '''
    mol = lib.chkfile.load_mol(filename)

    chkf = h5py.File(filename, 'r')
    if 'cub' not in chkf or 'u_ms_a' not in chkf['cub']:
        chkf.close()
        raise RuntimeError(
            "No grid U matrices found in the checkpoint (cub/ group is "
            "missing). Run acdft.cub_u_ms_pure (closed shell) or "
            "acdft.cub_u_ms_mix (open shell) on the target grid first.")
    if chkf['scf/wfntyp'][()] == b'R':
        occ_a = chkf['scf/occ_a'][()]
        vir_a = chkf['scf/vir_a'][()]
        u_ms_cub_a = chkf['cub/u_ms_a'][:, :, :]
        mocoef_a = chkf['scf/mocoef_a'][:, :]

        moval = dft.numint.eval_ao(mol, grids)
        moval = np.dot(moval, mocoef_a)
        orbprod = np.einsum('pi,pj->pij', moval[:, occ_a], moval[:, vir_a])
        lrf_a = -4 * np.einsum('pjb,qjb->pq', u_ms_cub_a, orbprod)
        lrf_b = None

        # cube_file(mol, 'lrf_fc_a.cub', lrf_a.ravel(), grid_point=grid_point, delta=delta)

    if chkf['scf/wfntyp'][()] == b'U':
        
        occ_a = chkf['scf/occ_a'][()]
        vir_a = chkf['scf/vir_a'][()]
        occ_b = chkf['scf/occ_b'][()]
        vir_b = chkf['scf/vir_b'][()]
        u_ms_cub_a = chkf['cub/u_ms_a'][:, :, :]
        u_ms_cub_b = chkf['cub/u_ms_b'][:, :, :]
        mocoef_a = chkf['scf/mocoef_a'][:, :]
        mocoef_b = chkf['scf/mocoef_b'][:, :]

        # alpha
        moval = dft.numint.eval_ao(mol, grids)
        moval = np.dot(moval, mocoef_a)
        orbprod = np.einsum('pi,pj->pij', moval[:, occ_a], moval[:, vir_a])
        lrf_a = -2 * np.einsum('pjb,qjb->pq', u_ms_cub_a, orbprod)

        # beta
        moval = dft.numint.eval_ao(mol, grids)
        moval = np.dot(moval, mocoef_b)
        orbprod = np.einsum('pi,pj->pij', moval[:, occ_b], moval[:, vir_b])
        lrf_b = -2 * np.einsum('pjb,qjb->pq', u_ms_cub_b, orbprod)

        # cube_file(mol, 'lrf_fc_a.cub', lrf_a.ravel(), grid_point=grid_point, delta=delta)
        # cube_file(mol, 'lrf_fc_b.cub', lrf_b.ravel(), grid_point=grid_point, delta=delta)
    chkf.close()
    return lrf_a, lrf_b


