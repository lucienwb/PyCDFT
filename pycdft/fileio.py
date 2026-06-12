import h5py
import numpy as np
from pyscf import dft, lib
import helper
import aim

def wfn_info(filename, mf, dfa, part):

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
        fxc = helper.eval_fxc(mf, dfa[0], dfa[1], dfa[2], spin="unpolarized")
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
        fxc = helper.eval_fxc(mf, dfa[0], dfa[1], dfa[2], spin="polarized")
    elif wfntyp == 'RO':
        raise NotImplementedError("CDFT evaluation for RO wavefunction not implemented")
    else:
        raise TypeError("Unknown wavefunction type")
    coords = mf.grids.coords
    weights = mf.grids.weights
    aoval = dft.numint.eval_ao(mf.mol, coords)
    wgt = aim.get_aimweights(mf, part)
    natom = mf.mol.natm
    qa = aim.get_aimcharges(mf, coords, weights, wgt)
    for i in range(natom):
        print("Atom {} charge is {}".format(i, qa[i]))
    nmo = len(moene_a)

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
    chkf.create_dataset("scf/dfa_fxc", data=fxc, dtype=np.float64) # LDA
    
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
    for i in range(0, (nmo // 5) + 1):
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
        for i in range(0, (nmo // 5) + 1):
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
    create_voxel_from_molecule(mol,grid_points,delta=5)

    Creates a voxel from the position of atoms in a molecule

    Parameters
    ----------
        mol : molecule_object
        grid_points : list of 3
            the number of points for each coordinates
        delta : float, optional
            the length added on all directiosn to the box containing all atomic centers

    Returns
    -------
        voxel_origin : list of 3
            the origin of the voxel
        voxel_matrix : 2d list
            the matrix of the voxel
    """

    nx,ny,nz = grid_points
    xmin,ymin,zmin = np.min(list_pos,axis=(0))
    xmax,ymax,zmax = np.max(list_pos,axis=(0))

    voxel_origin = [xmin-delta,ymin-delta,zmin-delta]

    x_step = (xmax - xmin + 2*delta)/nx
    y_step = (ymax - ymin + 2*delta)/ny
    z_step = (zmax - zmin + 2*delta)/nz

    voxel_matrix = [[x_step,0,0],[0,y_step,0],[0,0,z_step]]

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
        r : ndarray corresponding to the coordinates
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
    Names = mol.atom_charges()
    Pos = mol.atom_coords()
    return Names, Pos


def _write_vector_for_cube(file,vector):
    """Writes a vector in a file"""
    for elem in vector:
        long = len(str(abs(int(elem))))
        file.write(" "*(4-long))
        file.write("{:9.6f}".format(elem))

def _write_data_for_cube(file,vector):
    """Writes a vector in a file"""
    for elem in vector:
        m = int(np.sign(elem)/2-1/2)
        file.write(" "*(3+m))
        file.write("{:9.5e}".format(elem))

def _get_file_location(file):
    """gets the location of the file of the output of the molecule"""
    file_splitted = file.split("//")[:-1]
    file_location = ""

    for f in file_splitted:
        file_location += f
        file_location +="//"

    return file_location



def write_cube(file_name,cube,Names,list_pos,voxel_matrix,voxel_origin,grid_points,description="cube"):
    """
    write_cube(cube,file_name,description="cube")

    Writes a cube file of a 3D vector inside a folder called rgmol which will be located inside the folder containing the molecule.

    Parameters
    ----------
        cube : ndarray
            The 3D vector to be stored in the cube file
        file_name : str
            The name of the file
        description : str
            Description of the file inside the cube file

    Returns
    -------
        None
            The cube file is written
    """


    with open(file_name,"w") as file:
        file.write("Cube data generated by rgmol\n")
        file.write(description+"\n")

        #Number atoms and voxel origin
        num_atoms = str(len(Names))

        file.write(" "*(5-len(num_atoms)) +num_atoms)
        _write_vector_for_cube(file,voxel_origin)

        file.write("\n")

        #Number of points and voxel matrix

        grid_points_0 = str(grid_points[0])
        file.write(" "*(5-len(grid_points_0)) + grid_points_0)
        _write_vector_for_cube(file,voxel_matrix[0])
        file.write("\n")
        grid_points_1 = str(grid_points[1])
        file.write(" "*(5-len(grid_points_1)) + grid_points_1)
        _write_vector_for_cube(file,voxel_matrix[1])
        file.write("\n")
        grid_points_2 = str(grid_points[2])
        file.write(" "*(5-len(grid_points_2)) + grid_points_2)
        _write_vector_for_cube(file,voxel_matrix[2])
        file.write("\n")

        #Write atom positions
        for atom_name,atom_pos in zip(Names,list_pos):
            file.write(" "*(5-len(str(atom_name)))+str(atom_name))
            file.write(" "*(4-len(str(atom_name)))+"{:9.6f}".format(0))
            _write_vector_for_cube(file,atom_pos)
            file.write("\n")

        #Write cube
        for vec_x in cube:
            for vec_y in vec_x:
                line_length = grid_points[2]
                count = 0
                while count < line_length:
                    _write_data_for_cube(file,vec_y[count:count+6])
                    file.write('\n')
                    count+=6

def gen_cube(mol, grid_point=(50,50,50), delta=5):
    names, list_pos = extract_atom(mol)
    voxel_origin, voxel_matrix = create_voxel_from_molecule(list_pos, grid_point, delta=delta)
    xyz = create_coordinates_from_voxel(grid_point, voxel_origin, voxel_matrix)
    return np.array([xyz[0].ravel(), xyz[1].ravel(), xyz[2].ravel()]).T

def cube_file(mol, filename, funcval, grid_point=(50,50,50), delta=5):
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


