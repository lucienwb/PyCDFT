import numpy as np

def read_mo_energy(fchname, orb="alpha"):
    '''
    Read molecular orbital energies from a formatted checkpoint file.
    '''
    # load the file
    f = open(fchname, "r")
    contents = f.readlines()
    f.close()

    # define the energy block
    if orb == "alpha":
        tomatch = "Alpha Orbital Energies"
    elif orb == "beta":
        tomatch = "Beta Orbital Energies"

    # find the line number of the energy block
    for i, line in enumerate(contents):
        if line.startswith(tomatch):
            energy_line = i
            break
    
    # create MO energy array
    nmo = int(contents[energy_line].strip().split()[5])
    mo_energy = np.zeros(nmo)

    # assign the MO energies
    for i in range(0, (nmo // 5) + 1):
        tmp = contents[energy_line + 1 + i].strip().split()
        for x in range(5):
            if i * 5 + x >= nmo:
                break
            mo_energy[i * 5 + x] = float(tmp[x])

    return mo_energy


