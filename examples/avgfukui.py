import numpy as np
import h5py

def get_fukui(filename):
    with h5py.File(filename, 'r') as f:
        wfntyp = f['scf/wfntyp'][()]
        if wfntyp == b'R':
            ff_a = f['cdft/ff_a'][:]
            occ_a = f['scf/occ_a'][()]
            vir_a = f['scf/vir_a'][()]
            moene_occ = f['scf/moene_a'][occ_a]
            moene_vir = f['scf/moene_a'][vir_a]
            return wfntyp, ff_a, occ_a, vir_a, moene_occ, moene_vir
        elif wfntyp == b'U':
            ff_a = f['cdft/ff_a'][:]
            ff_b = f['cdft/ff_b'][:]
            occ_a = f['scf/occ_a'][()]
            vir_a = f['scf/vir_a'][()]
            occ_b = f['scf/occ_b'][()]
            vir_b = f['scf/vir_b'][()]
            moene_occ = np.concatenate((
                f['scf/moene_a'][occ_a],
                f['scf/moene_b'][occ_b]
            ))
            moene_vir = np.concatenate((
                f['scf/moene_a'][vir_a],
                f['scf/moene_b'][vir_b]
            ))
            return wfntyp, ff_a, ff_b, occ_a, vir_a, occ_b, vir_b, moene_occ, moene_vir
        else:
            raise ValueError(f"Unsupported wfntyp: {wfntyp}")

def weight_boltzmann(moene_occ, moene_vir, temp=298.15):
    kb = 3.166811563e-6  # Hartree/K
    beta = 1.0 / (kb * temp)
    # Fukui minus (occupied)
    x_occ = beta * moene_occ
    x_occ -= np.max(x_occ)  # for numerical stability
    w_occ = np.exp(x_occ)
    ret_occ = w_occ / np.sum(w_occ)
    # Fukui plus (virtual)
    x_vir = -beta * moene_vir
    x_vir -= np.max(x_vir)  # for numerical stability
    w_vir = np.exp(x_vir)
    ret_vir = w_vir / np.sum(w_vir)
    return ret_occ, ret_vir

def weight_fermi_dirac(moene_occ, moene_vir, temp=298.15):
    kb = 3.166811563e-6  # Hartree/K
    beta = 1.0 / (kb * temp)
    # Fukui minus (occupied)
    mu_occ = moene_occ.max()
    x_occ = -beta * (moene_occ - mu_occ)
    x_occ = np.clip(x_occ, -700, 700)
    ret_occ = 1.0 / (1.0 + np.exp(x_occ))
    ret_occ /= ret_occ.sum()
    # Fukui plus (virtual)
    mu_vir = moene_vir.min()
    x_vir = beta * (moene_vir - mu_vir)
    x_vir = np.clip(x_vir, -700, 700)
    ret_vir = 1.0 / (1.0 + np.exp(x_vir))
    ret_vir /= ret_vir.sum()
    return ret_occ, ret_vir

def average_fukui(filename, temp=298.15, part='bz'):
    data = get_fukui(filename)
    if data[0] == b'R':
        _, ff_a, occ_a, vir_a, moene_occ, moene_vir = data
        if part == 'bz':
            w_occ, w_vir = weight_boltzmann(moene_occ, moene_vir, temp)
        elif part == 'fd':
            w_occ, w_vir = weight_fermi_dirac(moene_occ, moene_vir, temp)
        else:
            raise ValueError(f"Unsupported part: {part}")
        ff_occ = np.sum(w_occ * ff_a[:, occ_a], axis=1)
        ff_vir = np.sum(w_vir * ff_a[:, vir_a], axis=1)
    elif data[0] == b'U':
        _, ff_a, ff_b, occ_a, vir_a, occ_b, vir_b, moene_occ, moene_vir = data
        if part == 'bz':
            w_occ, w_vir = weight_boltzmann(moene_occ, moene_vir, temp)
        elif part == 'fd':
            w_occ, w_vir = weight_fermi_dirac(moene_occ, moene_vir, temp)
        ff_occ = np.sum(w_occ * np.concatenate((ff_a[:, occ_a], ff_b[:, occ_b]), axis=1), axis=1)
        ff_vir = np.sum(w_vir * np.concatenate((ff_a[:, vir_a], ff_b[:, vir_b]), axis=1), axis=1)
    else:
        raise ValueError(f"Unsupported wfntyp: {data[0]}")
    return ff_occ, ff_vir, w_occ, w_vir

filename = 'H2O_bs.h5'
ff_occ, ff_vir, _, _ = average_fukui(filename, temp=298.15, part='fd')

print("Average Fukui minus (occupied):", ff_occ)
print("Average Fukui plus (virtual):", ff_vir)

