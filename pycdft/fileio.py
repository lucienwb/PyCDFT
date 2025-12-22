import numpy as np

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

