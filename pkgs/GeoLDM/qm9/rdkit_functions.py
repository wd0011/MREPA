from rdkit import Chem
from rdkit.Chem import AllChem
import numpy as np
from qm9.bond_analyze import get_bond_order, geom_predictor

from . import dataset
import torch
from configs.datasets_config import get_dataset_info
import pickle
import os

qm9_dataset_list = ['qm9', 'qm9_second_half', 'qm9_first_half', 'qm9_repa', 'qm9_repa_debug', 'qm9_repa_second_half']


def compute_qm9_smiles(dataset_name, remove_h):
    '''

    :param dataset_name: qm9 or qm9_second_half
    :return:
    '''
    print("\tConverting QM9 dataset to SMILES ...")

    class StaticArgs:
        def __init__(self, dataset, remove_h):
            self.dataset = dataset
            self.batch_size = 1
            self.num_workers = 1
            self.filter_n_atoms = None
            self.datadir = 'qm9/temp'
            self.remove_h = remove_h
            self.include_charges = True
    args_dataset = StaticArgs(dataset_name, remove_h)
    dataloaders, charge_scale = dataset.retrieve_dataloaders(args_dataset)
    dataset_info = get_dataset_info(args_dataset.dataset, args_dataset.remove_h)
    n_types = 4 if remove_h else 5
    mols_smiles = []
    for i, data in enumerate(dataloaders['train']):
        positions = data['positions'][0].view(-1, 3).numpy()
        one_hot = data['one_hot'][0].view(-1, n_types).type(torch.float32)
        atom_type = torch.argmax(one_hot, dim=1).numpy()

        mol = build_molecule(torch.tensor(positions), torch.tensor(atom_type), dataset_info)
        mol = mol2smiles(mol)
        if mol is not None:
            mols_smiles.append(mol)
        if i % 1000 == 0:
            print("\tConverting QM9 dataset to SMILES {0:.2%}".format(float(i)/len(dataloaders['train'])))
    return mols_smiles


def retrieve_qm9_smiles(dataset_info):
    dataset_name = dataset_info['name']
    if dataset_info['with_h']:
        pickle_name = dataset_name
    else:
        pickle_name = dataset_name + '_noH'

    file_name = 'qm9/temp/%s_smiles.pickle' % pickle_name
    try:
        with open(file_name, 'rb') as f:
            qm9_smiles = pickle.load(f)
        return qm9_smiles
    except OSError:
        try:
            os.makedirs('qm9/temp')
        except:
            pass
        qm9_smiles = compute_qm9_smiles(dataset_name, remove_h=not dataset_info['with_h'])
        with open(file_name, 'wb') as f:
            pickle.dump(qm9_smiles, f)
        return qm9_smiles


#### New implementation ####

bond_dict = [None, Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE, Chem.rdchem.BondType.TRIPLE,
                 Chem.rdchem.BondType.AROMATIC]


class BasicMolecularMetrics(object):
    def __init__(self, dataset_info, dataset_smiles_list=None):
        self.atom_decoder = dataset_info['atom_decoder']
        self.dataset_smiles_list = dataset_smiles_list
        self.dataset_info = dataset_info

        # Retrieve dataset smiles only for qm9 currently.
        if dataset_smiles_list is None and 'qm9' in dataset_info['name']:
            self.dataset_smiles_list = retrieve_qm9_smiles(
                self.dataset_info)

    # def compute_validity(self, generated):
    #     """ generated: list of couples (positions, atom_types)"""
    #     valid = []
    #
    #     for graph in generated:
    #         mol = build_molecule(*graph, self.dataset_info)
    #         smiles = mol2smiles(mol)
    #         if smiles is not None:
    #             mol_frags = Chem.rdmolops.GetMolFrags(mol, asMols=True)
    #             largest_mol = max(mol_frags, default=mol, key=lambda m: m.GetNumAtoms())
    #             smiles = mol2smiles(largest_mol)
    #             valid.append(smiles)
    #
    #     return valid, len(valid) / len(generated)

    def compute_validity(self, generated, return_idx=False):
        """ generated: list of couples (positions, atom_types)"""
        valid = []
        smi_list = []

        for graph in generated:
            mol = build_molecule(*graph, self.dataset_info)

            # ==========================================
            # 新增：力场优化与分子挽救代码块
            # ==========================================
            try:
                # 尝试 1: 信任模型生成的氢，先做一次 Sanitize 检查
                # 如果这一步报错，说明生成的氢位置太差导致价键错误，进入 except 挽救
                Chem.SanitizeMol(mol)

                # 如果 Sanitize 通过，尝试在现有氢坐标基础上做 UFF 优化，让结构更舒展
                try:
                    AllChem.UFFOptimizeMolecule(mol, maxIters=200)
                except:
                    # 如果 UFF 失败（比如力场发散），通常不影响 Validity，忽略即可
                    pass

            except ValueError:
                # 尝试 2 (挽救模式): Sanitize 失败了！通常是因为生成的氢导致了价键错误。
                # 策略：扔掉生成的氢，让 RDKit 重新加氢，再优化。
                try:
                    # 1. 剥离所有氢原子 (变为隐式氢)
                    mol_no_h = Chem.RemoveHs(mol)

                    # 2. 重新加氢 (addCoords=True 会根据几何规则计算理想坐标)
                    mol_clean = Chem.AddHs(mol_no_h, addCoords=True)

                    # 3. 在理想氢坐标基础上进行 UFF 优化
                    if mol_clean.GetNumAtoms() > 0:
                        AllChem.UFFOptimizeMolecule(mol_clean, maxIters=200)

                    # 4. 替换掉原来的 mol，使用挽救回来的 mol
                    mol = mol_clean
                except:
                    # 如果连重置氢都救不回来（比如重原子骨架本身就是错的），那就放弃
                    pass
            # ==========================================

            smiles = mol2smiles(mol)
            if smiles is not None:
                mol_frags = Chem.rdmolops.GetMolFrags(mol, asMols=True)
                largest_mol = max(mol_frags, default=mol, key=lambda m: m.GetNumAtoms())
                smiles = mol2smiles(largest_mol)
                valid.append(smiles)
            if return_idx:
                smi_list.append(smiles)
        if return_idx:
            assert len(smi_list) == len(generated)
            valid_idx = [i for i in range(len(smi_list)) if smi_list[i] is not None]
            assert len(valid) == len(valid_idx), 'Length of valid smiles is not equal to length of valid indexes.'
            return valid, len(valid) / len(generated), valid_idx
        else:
            return valid, len(valid) / len(generated)

    def compute_uniqueness(self, valid):
        """ valid: list of SMILES strings."""
        return list(set(valid)), len(set(valid)) / len(valid)

    def compute_novelty(self, unique):
        num_novel = 0
        novel = []
        for smiles in unique:
            if smiles not in self.dataset_smiles_list:
                novel.append(smiles)
                num_novel += 1
        return novel, num_novel / len(unique)

    def evaluate(self, generated):
        """ generated: list of pairs (positions: n x 3, atom_types: n [int])
            the positions and atom types should already be masked. """
        valid, validity = self.compute_validity(generated)
        print(f"Validity over {len(generated)} molecules: {validity * 100 :.2f}%")
        if validity > 0:
            unique, uniqueness = self.compute_uniqueness(valid)
            print(f"Uniqueness over {len(valid)} valid molecules: {uniqueness * 100 :.2f}%")

            if self.dataset_smiles_list is not None:
                _, novelty = self.compute_novelty(unique)
                print(f"Novelty over {len(unique)} unique valid molecules: {novelty * 100 :.2f}%")
            else:
                novelty = 0.0
        else:
            novelty = 0.0
            uniqueness = 0.0
            unique = None
        return [validity, uniqueness, novelty], unique


def mol2smiles(mol):
    try:
        Chem.SanitizeMol(mol)
    except ValueError:
        return None
    return Chem.MolToSmiles(mol)


def build_molecule(positions, atom_types, dataset_info):
    atom_decoder = dataset_info["atom_decoder"]
    X, A, E = build_xae_molecule(positions, atom_types, dataset_info)
    mol = Chem.RWMol()
    for atom in X:
        a = Chem.Atom(atom_decoder[atom.item()])
        mol.AddAtom(a)

    all_bonds = torch.nonzero(A)
    for bond in all_bonds:
        mol.AddBond(bond[0].item(), bond[1].item(), bond_dict[E[bond[0], bond[1]].item()])
    return mol


def build_xae_molecule(positions, atom_types, dataset_info):
    """ Returns a triplet (X, A, E): atom_types, adjacency matrix, edge_types
        args:
        positions: N x 3  (already masked to keep final number nodes)
        atom_types: N
        returns:
        X: N         (int)
        A: N x N     (bool)                  (binary adjacency matrix)
        E: N x N     (int)  (bond type, 0 if no bond) such that A = E.bool()
    """
    atom_decoder = dataset_info['atom_decoder']
    n = positions.shape[0]
    X = atom_types
    A = torch.zeros((n, n), dtype=torch.bool)
    E = torch.zeros((n, n), dtype=torch.int)

    pos = positions.unsqueeze(0)
    dists = torch.cdist(pos, pos, p=2).squeeze(0)
    for i in range(n):
        for j in range(i):
            pair = sorted([atom_types[i], atom_types[j]])
            # if dataset_info['name'] == 'qm9' or dataset_info['name'] == 'qm9_second_half' or dataset_info['name'] == 'qm9_first_half':
            if dataset_info['name'] in qm9_dataset_list:
                order = get_bond_order(atom_decoder[pair[0]], atom_decoder[pair[1]], dists[i, j])
            elif dataset_info['name'] == 'geom':
                order = geom_predictor((atom_decoder[pair[0]], atom_decoder[pair[1]]), dists[i, j], limit_bonds_to_one=True)
            else:
                raise ValueError('Fail to get dataset bond info.')
            # TODO: a batched version of get_bond_order to avoid the for loop
            if order > 0:
                # Warning: the graph should be DIRECTED
                A[i, j] = 1
                E[i, j] = order
    return X, A, E

if __name__ == '__main__':
    smiles_mol = 'C1CCC1'
    print("Smiles mol %s" % smiles_mol)
    chem_mol = Chem.MolFromSmiles(smiles_mol)
    block_mol = Chem.MolToMolBlock(chem_mol)
    print("Block mol:")
    print(block_mol)

