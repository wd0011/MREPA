import os
import pathlib
from typing import Any, Sequence, Optional
import urllib
from urllib.request import urlopen
from logging import getLogger

import torch
from torch.nn.utils.rnn import pad_sequence
import tarfile
import numpy as np
from torch.utils.data import Dataset

logger = getLogger(__name__)

charge_dict = {'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9}
charge_inverse_dict = {1: 'H', 6: 'C', 7: 'N', 8: 'O', 9: 'F'}

class MolDataset(Dataset):
    """
    A :class:`MolDataset` class is responsible for interface of molecular dataset.
    """

    def __init__(self, data, label=None):
        self.data = data
        self.label = label if label is not None else np.zeros((len(data), 1))

    def __getitem__(self, idx):
        return self.data[idx], self.label[idx]

    def __len__(self):
        return len(self.data)

def get_unimolv2_latent_repr(data, model_path='', model_size='84m', output_dim=1, device='cpu', atom_repr=False, pair_repr=False):
    # 分类模型，output_dim=2；回归模型，output_dim=1.
    # 模型大小，'84m'，'164m'，'310m'，'570m'，'1.1B'。
    from unimol_tools.data import DataHub
    from unimol_tools.models import UniMolV2Model
    from unimol_tools.tasks import Trainer
    task = 'repr'
    batch_size = 128
    config = {
        'data_type': 'molecule',
        'remove_hs': False,
        'model_name': 'unimolv2',
        'model_size': model_size,
        'anomaly_clean': True,
        'smiles_col': 'smiles'
    } # 这里要把data修改成 dict of atoms and coordinates，e.g. {'atoms': ['C', 'C', 'C'], 'coordinates': [[0, 0, 0], [0, 0, 1], [0, 0, 2]]}
    datahub = DataHub(data=data,
                      task=task,
                      is_train=False,
                      **config,
                      )
    dataset = MolDataset(datahub.data['unimol_input'])
    model = UniMolV2Model(output_dim=output_dim, model_size=model_size).to(device)
    if model_path:
        model.load_state_dict(torch.load(model_path, map_location=device)['model_state_dict'])
    trainer = Trainer(task=task, cuda=device, batch_size=batch_size)
    data_repr = trainer.inference(model, return_repr=True, return_atomic_reprs=atom_repr, return_pair_reprs=pair_repr,
                                  dataset=dataset)

    # if atom_repr:
    #     data_repr = [dict(zip(data_repr.keys(), values)) for values in zip(*data_repr.values())]
    # else:
    #     data_repr = [{'cls_repr': cr} for cr in data_repr['cls_repr']]
    return data_repr

def fetch_heavy_atom_info(atoms, coords, masks):
    atoms = [a for a, m in zip(atoms, masks) if m]
    coords = [c for c, m in zip(coords, masks) if m]
    return atoms, coords

# Check if a string can be converted to an int, without throwing an error.
def is_int(str):
    try:
        int(str)
        return True
    except:
        return False

# Cleanup. Use try-except to avoid race condition.
def cleanup_file(file, cleanup=True):
    if cleanup:
        try:
            os.remove(file)
        except OSError:
            pass

def download_data(url, outfile='', binary=False):
    """
    Downloads data from a URL and returns raw data.

    Parameters
    ----------
    url : str
        URL to get the data from
    outfile : str, optional
        Where to save the data.
    binary : bool, optional
        If true, writes data in binary.
    """
    # Try statement to catch downloads.
    try:
        # Download url using urlopen
        with urlopen(url) as f:
            data = f.read()
        logger.info('Data download success!')
        success = True
    except:
        logger.info('Data download failed!')
        success = False

    if binary:
        # If data is binary, use 'wb' if outputting to file
        writeflag = 'wb'
    else:
        # If data is string, convert to string and use 'w' if outputting to file
        writeflag = 'w'
        data = data.decode('utf-8')

    if outfile:
        logger.info('Saving downloaded data to file: {}'.format(outfile))

        with open(outfile, writeflag) as f:
            f.write(data)

    return data, success

def gen_splits_gdb9(gdb9dir, cleanup=True):
    """
    Generate GDB9 training/validation/test splits used.

    First, use the file 'uncharacterized.txt' in the GDB9 figshare to find a
    list of excluded molecules.

    Second, create a list of molecule ids, and remove the excluded molecule
    indices.

    Third, assign 100k molecules to the training set, 10% to the test set,
    and the remaining to the validation set.

    Finally, generate torch.tensors which give the molecule ids for each
    set.
    """
    logger.info('Splits were not specified! Automatically generating.')
    gdb9_url_excluded = 'https://ndownloader.figshare.com/files/3195404'
    gdb9_txt_excluded = os.path.join(gdb9dir, 'uncharacterized.txt')
    os.makedirs(gdb9dir, exist_ok=True)
    if not os.path.isfile(gdb9_txt_excluded) or os.path.getsize(gdb9_txt_excluded) == 0:
        temporary_path = gdb9_txt_excluded + ".download"
        urllib.request.urlretrieve(gdb9_url_excluded, filename=temporary_path)
        os.replace(temporary_path, gdb9_txt_excluded)

    # First get list of excluded indices
    excluded_strings = []
    with open(gdb9_txt_excluded) as f:
        lines = f.readlines()
        excluded_strings = [line.split()[0]
                            for line in lines if len(line.split()) > 0]

    excluded_idxs = [int(idx) - 1 for idx in excluded_strings if is_int(idx)]

    assert len(excluded_idxs) == 3054, 'There should be exactly 3054 excluded atoms. Found {}'.format(
        len(excluded_idxs))

    # Now, create a list of indices
    Ngdb9 = 133885
    Nexcluded = 3054

    included_idxs = np.array(
        sorted(list(set(range(Ngdb9)) - set(excluded_idxs))))

    # Now generate random permutations to assign molecules to training/validation/test sets.
    Nmols = Ngdb9 - Nexcluded

    Ntrain = 100000
    Ntest = int(0.1*Nmols)
    Nvalid = Nmols - (Ntrain + Ntest)

    # Generate random permutation
    np.random.seed(0)
    data_perm = np.random.permutation(Nmols)

    # Now use the permutations to generate the indices of the dataset splits.
    # train, valid, test, extra = np.split(included_idxs[data_perm], [Ntrain, Ntrain+Nvalid, Ntrain+Nvalid+Ntest])

    train, valid, test, extra = np.split(
        data_perm, [Ntrain, Ntrain+Nvalid, Ntrain+Nvalid+Ntest])

    assert(len(extra) == 0), 'Split was inexact {} {} {} {}'.format(
        len(train), len(valid), len(test), len(extra))

    train = included_idxs[train]
    valid = included_idxs[valid]
    test = included_idxs[test]

    splits = {'train': train, 'valid': valid, 'test': test}

    # Cleanup
    cleanup_file(gdb9_txt_excluded, cleanup)

    return splits


def process_xyz_files(data, process_file_fn, file_ext=None, file_idx_list=None, stack=True,
                      repr_model_size='1.1B', repr_model_path='', device=None):
    """
    Take a set of datafiles and apply a predefined data processing script to each
    one. Data can be stored in a directory, tarfile, or zipfile. An optional
    file extension can be added.

    Parameters
    ----------
    data : str
        Complete path to datafiles. Files must be in a directory, tarball, or zip archive.
    process_file_fn : callable
        Function to process files. Can be defined externally.
        Must input a file, and output a dictionary of properties, each of which
        is a torch.tensor. Dictionary must contain at least three properties:
        {'num_elements', 'charges', 'positions'}
    file_ext : str, optional
        Optionally add a file extension if multiple types of files exist.
    file_idx_list : ?????, optional
        Optionally add a file filter to check a file index is in a
        predefined list, for example, when constructing a train/valid/test split.
    stack : bool, optional
        ?????
    """
    if not device:
        device = torch.device(f"cuda" if torch.cuda.is_available() else "cpu")
    if tarfile.is_tarfile(data):
        tardata = tarfile.open(data, 'r')
        files = tardata.getmembers()

        readfile = lambda data_pt: tardata.extractfile(data_pt)

    elif os.is_dir(data):
        files = os.listdir(data)
        files = [os.path.join(data, file) for file in files]

        readfile = lambda data_pt: open(data_pt, 'r')

    else:
        raise ValueError('Can only read from directory or tarball archive!')

    # Use only files that end with specified extension.
    if file_ext is not None:
        files = [file for file in files if file.endswith(file_ext)]

    # Use only files that match desired filter.
    if file_idx_list is not None:
        files = [file for idx, file in enumerate(files) if idx in file_idx_list]

    # Now loop over files using readfile function defined above
    # Process each file accordingly using process_file_fn

    molecules = []
    for file in files:
        with readfile(file) as openfile:
            molecules.append(process_file_fn(openfile))

    # Check that all molecules have the same set of items in their dictionary:
    mol_num = len(molecules)
    props = molecules[0].keys()
    assert all(props == mol.keys() for mol in molecules), 'All molecules must have same set of properties/keys!'

    # Convert list-of-dicts to dict-of-lists
    molecules = {prop: [mol[prop] for mol in molecules] for prop in props}

    heavy_atoms = []
    heavy_atom_coords = []
    for idx in range(mol_num):
        atoms = []
        for c in molecules['charges'][idx]:
            atoms.append(charge_inverse_dict[int(c)])
        ha, hc = fetch_heavy_atom_info(atoms, molecules['positions'][idx].tolist(),
                                       molecules['heavy_atom_mask'][idx])
        heavy_atoms.append(ha)
        heavy_atom_coords.append(hc)
    data_infos = {'atoms': heavy_atoms, 'coordinates': heavy_atom_coords}

    reprs = get_unimolv2_latent_repr(data_infos, model_path=repr_model_path,
                                     model_size=repr_model_size, output_dim=1, device=device,
                                     atom_repr=True,
                                     pair_repr=True)

    new_reprs = dict()
    for key, vals in reprs.items():
        if key == 'atomic_symbol' or key == 'atomic_coords':
            continue
        if key == "pair_reprs":
            new_vals = []
            mask_vals = []
            for v in vals:
                diag_mask = ~torch.eye(v.shape[0], dtype=torch.bool).flatten()
                v = torch.tensor(v, dtype=torch.float32).reshape(-1, v.shape[-1])
                new_vals.append(v)
                mask_vals.append(diag_mask)
            new_reprs[key] = new_vals
            new_reprs['pair_diag_mask'] = mask_vals
        else:
            new_vals = []
            for v in vals:
                v = torch.tensor(v, dtype=torch.float32)
                new_vals.append(v)
            new_reprs[key] = new_vals

    molecules.update(new_reprs)
    # If stacking is desireable, pad and then stack.
    if stack:
        molecules = {key: pad_sequence(val, batch_first=True) if val[0].dim() > 0 else torch.stack(val) for key, val in molecules.items()}

    return molecules

def process_xyz_gdb9(datafile):
    """
    Read xyz file and return a molecular dict with number of atoms, energy, forces, coordinates and atom-type for the gdb9 dataset.

    Parameters
    ----------
    datafile : python file object
        File object containing the molecular data in the MD17 dataset.

    Returns
    -------
    molecule : dict
        Dictionary containing the molecular properties of the associated file object.

    Notes
    -----
    TODO : Replace breakpoint with a more informative failure?
    """
    xyz_lines = [line.decode('UTF-8') for line in datafile.readlines()]

    num_atoms = int(xyz_lines[0])
    mol_props = xyz_lines[1].split()
    mol_xyz = xyz_lines[2:num_atoms+2]
    mol_freq = xyz_lines[num_atoms+2]

    atoms, atom_charges, atom_positions = [], [], []
    for line in mol_xyz:
        atom, posx, posy, posz, _ = line.replace('*^', 'e').split()
        atoms.append(atom)
        atom_charges.append(charge_dict[atom])
        atom_positions.append([float(posx), float(posy), float(posz)])

    prop_strings = ['tag', 'index', 'A', 'B', 'C', 'mu', 'alpha', 'homo', 'lumo', 'gap', 'r2', 'zpve', 'U0', 'U', 'H', 'G', 'Cv']
    prop_strings = prop_strings[1:]
    mol_props = [int(mol_props[1])] + [float(x) for x in mol_props[2:]]
    mol_props = dict(zip(prop_strings, mol_props))
    mol_props['omega1'] = max(float(omega) for omega in mol_freq.split())

    molecule = {'num_atoms': num_atoms, 'charges': atom_charges, 'positions': atom_positions}
    molecule.update(mol_props)
    molecule = {key: torch.tensor(val) for key, val in molecule.items()}

    molecule['heavy_atom_mask'] = molecule['charges'] > 1

    # heavy_atom_mask = (molecule['charges'] > 1).unsqueeze(0)
    # cumulative_valid = heavy_atom_mask.cummin(dim=1).values
    # has_false_before_true = (~cumulative_valid) & heavy_atom_mask
    # abnormal_mask = has_false_before_true.any(dim=1)
    return molecule

def get_thermo_dict(gdb9dir, cleanup=True):
    """
    Get dictionary of thermochemical energy to subtract off from
    properties of molecules.

    Probably would be easier just to just precompute this and enter it explicitly.
    """
    # Download thermochemical energy
    logger.info('Downloading thermochemical energy.')
    gdb9_url_thermo = 'https://ndownloader.figshare.com/files/3195395'
    gdb9_txt_thermo = os.path.join(gdb9dir, 'atomref.txt')

    if not os.path.isfile(gdb9_txt_thermo) or os.path.getsize(gdb9_txt_thermo) == 0:
        temporary_path = gdb9_txt_thermo + ".download"
        urllib.request.urlretrieve(gdb9_url_thermo, filename=temporary_path)
        os.replace(temporary_path, gdb9_txt_thermo)

    # Loop over file of thermochemical energies
    therm_targets = ['zpve', 'U0', 'U', 'H', 'G', 'Cv']

    # Dictionary that
    id2charge = {'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9}

    # Loop over file of thermochemical energies
    therm_energy = {target: {} for target in therm_targets}
    with open(gdb9_txt_thermo) as f:
        for line in f:
            # If line starts with an element, convert the rest to a list of energies.
            split = line.split()

            # Check charge corresponds to an atom
            if len(split) == 0 or split[0] not in id2charge.keys():
                continue

            # Loop over learning targets with defined thermochemical energy
            for therm_target, split_therm in zip(therm_targets, split[1:]):
                therm_energy[therm_target][id2charge[split[0]]
                                           ] = float(split_therm)

    # Cleanup file when finished.
    cleanup_file(gdb9_txt_thermo, cleanup)

    return therm_energy


def add_thermo_targets(data, therm_energy_dict):
    """
    Adds a new molecular property, which is the thermochemical energy.

    Parameters
    ----------
    data : ?????
        QM9 dataset split.
    therm_energy : dict
        Dictionary of thermochemical energies for relevant properties found using :get_thermo_dict:
    """
    # Get the charge and number of charges
    charge_counts = get_unique_charges(data['charges'])

    # Now, loop over the targets with defined thermochemical energy
    for target, target_therm in therm_energy_dict.items():
        thermo = np.zeros(len(data[target]))

        # Loop over each charge, and multiplicity of the charge
        for z, num_z in charge_counts.items():
            if z == 0:
                continue
            # Now add the thermochemical energy per atomic charge * the number of atoms of that type
            thermo += target_therm[z] * num_z

        # Now add the thermochemical energy as a property
        data[target + '_thermo'] = thermo

    return data


def get_unique_charges(charges):
    """
    Get count of each charge for each molecule.
    """
    # Create a dictionary of charges
    charge_counts = {z: np.zeros(len(charges), dtype=np.int64)
                     for z in np.unique(charges)}
    print(charge_counts.keys())

    # Loop over molecules, for each molecule get the unique charges
    for idx, mol_charges in enumerate(charges):
        # For each molecule, get the unique charge and multiplicity
        for z, num_z in zip(*np.unique(mol_charges, return_counts=True)):
            # Store the multiplicity of each charge in charge_counts
            charge_counts[z][idx] = num_z

    return charge_counts
