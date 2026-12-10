
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
import msgpack
import os
from tqdm import tqdm
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import BatchSampler, DataLoader, Dataset, SequentialSampler
import argparse
from unimol_tools.utils import pad_1d_tokens, pad_2d, pad_coords
from unimol_tools.data.conformer import UniMolV2Feature
from unimol_tools.models import UniMolV2Model

from configs.datasets_config import geom_with_h


class MolDataset(Dataset):
    '''
    A :class:`MolDataset` class is responsible for interface of molecular dataset.
    '''

    def __init__(self, data, label=None):
        self.data = data
        self.label = label if label is not None else np.zeros((len(data), 1))

    def __getitem__(self, idx):
        return self.data[idx], self.label[idx]

    def __len__(self):
        return len(self.data)


def build_atom_lut(dataset_info):
    # atomic_nb:  [1, 5, 6, 7, ...]
    # atom_decoder: ['H','B','C',...]
    atomic_nb = np.array(dataset_info['atomic_nb'])
    atom_decoder = np.array(dataset_info['atom_decoder'])

    # Max atom number，for example 83.
    max_z = atomic_nb.max()
    lut = np.empty(max_z + 1, dtype=object)
    lut[:] = None

    for z, sym in zip(atomic_nb, atom_decoder):
        lut[z] = sym

    return lut

def fast_map_atomic_nb_to_symbol(numbers, lut):
    # numbers: [n_atoms] int32/64 array of atomic numbers
    # check illeagal atom
    unique_vals = np.unique(numbers)
    invalid = unique_vals[(unique_vals > lut.shape[0] - 1) | (lut[unique_vals] == None)]
    if len(invalid) > 0:
        raise ValueError(f'Unknown Atom number: {invalid}，please check atomic_nb！')
    return lut[numbers]


def load_split_data(conformation_file, val_proportion=0.1, test_proportion=0.1,
                    filter_size=None, return_indices=False):
    from pathlib import Path
    path = Path(conformation_file)
    base_path = path.parent.absolute()

    # base_path = os.path.dirname(conformation_file)
    all_data = np.load(conformation_file)  # 2d array: num_atoms x 5

    mol_id = all_data[:, 0].astype(int)
    conformers = all_data[:, 1:]
    # Get ids corresponding to new molecules
    split_indices = np.nonzero(mol_id[:-1] - mol_id[1:])[0] + 1
    data_list = np.split(conformers, split_indices)

    # Filter based on molecule size.
    if filter_size is not None:
        # Keep only molecules <= filter_size
        data_list = [molecule for molecule in data_list
                     if molecule.shape[0] <= filter_size]

        assert len(data_list) > 0, 'No molecules left after filter.'

    # # CAREFUL! Only for first time run:
    # perm = np.random.permutation(len(data_list)).astype('int32')
    # print('Warning, currently taking a random permutation for '
    #       'train/val/test partitions, this needs to be fixed for'
    #       'reproducibility.')
    # assert not os.path.exists(os.path.join(base_path, 'geom_permutation.npy'))
    # np.save(os.path.join(base_path, 'geom_permutation.npy'), perm)
    # del perm

    perm = np.load(os.path.join(base_path, 'geom_permutation.npy'))
    data_list = [data_list[i] for i in perm]

    num_mol = len(data_list)
    val_index = int(num_mol * val_proportion)
    test_index = val_index + int(num_mol * test_proportion)

    val_indices = perm[:val_index]
    test_indices = perm[val_index:test_index]
    train_indices = perm[test_index:]

    # 返回结构改成同时包含分子数据和原始索引
    if return_indices:
        return {
            'train': train_indices,
            'val': val_indices,
            'test': test_indices
        }
    val_data = data_list[:val_index]
    test_data = data_list[val_index:test_index]
    train_data = data_list[test_index:]
    return {
        'train': {'mols': train_data, 'indices': train_indices},
        'val': {'mols': val_data, 'indices': val_indices},
        'test': {'mols': test_data, 'indices': test_indices},
    }


# def fetch_heavy_atom_info(atoms, coords, masks):
#     atoms = [a for a, m in zip(atoms, masks) if m]
#     coords = [c for c, m in zip(coords, masks) if m]
#     return atoms, coords

# def fetch_heavy_atom_info_np(atoms, coords, masks):
#     # atoms: np.array of str (symbol) or int
#     # coords: np.array (n_atom, 3)
#     # masks: np.array(bool) (n_atom,)
#     atoms = [a for a, m in zip(atoms, masks) if m]
#     coords = [c for c, m in zip(coords, masks) if m]
#     return atoms[masks], coords[masks]




def unimol_data_collate_fn(samples):
    '''
    Custom collate function for batch processing non-MOF data.

    :param samples: A list of sample data.

    :return: A tuple containing a batch dictionary and labels.
    '''
    batch = {}
    for k in samples[0].keys():
        if k == 'atom_feat':
            v = pad_coords([s[k] for s in samples], pad_idx=0, dim=8)
        elif k == 'atom_mask':
            v = pad_1d_tokens([s[k] for s in samples], pad_idx=0)
        elif k == 'edge_feat':
            v = pad_2d([s[k] for s in samples], pad_idx=0, dim=3)
        elif k == 'shortest_path':
            v = pad_2d([s[k] for s in samples], pad_idx=0)
        elif k == 'degree':
            v = pad_1d_tokens([s[k] for s in samples], pad_idx=0)
        elif k == 'pair_type':
            v = pad_2d([s[k] for s in samples], pad_idx=0, dim=2)
        elif k == 'attn_bias':
            v = pad_2d([s[k] for s in samples], pad_idx=0)
        elif k == 'src_tokens':
            v = pad_1d_tokens([s[k] for s in samples], pad_idx=0)
        elif k == 'src_coord':
            v = pad_coords([s[k] for s in samples], pad_idx=0)
        batch[k] = v
    return batch



def preprocess_and_save_on_disk(split_data, dataset_info, device, model_size,
                                save_dir, max_mols_per_split=None,
                                batch_size=128):
    '''
    split_data: dict
      {
        'train': {'mols': [mol_ndarray,...], 'indices': [int,...]},
        'val':   {'mols': [...],             'indices': [...]},
        'test':  {'mols': [...],             'indices': [...]},
      }
    save_dir: 形如 /.../geom/processed
    每个 split 下保存独立的 <orig_idx>.npz，其中 orig_idx 来自 geom_permutation.npy
    '''
    os.makedirs(save_dir, exist_ok=True)
    id2atom = dict(zip(dataset_info['atomic_nb'], dataset_info['atom_decoder']))
    atom_lut = build_atom_lut(dataset_info)  # 只需要建一次
    repr_model = UniMolV2Model(output_dim=1, model_size=model_size).to(device)
    repr_model.eval()
    torch.set_grad_enabled(False)
    feature_extractor = UniMolV2Feature()

    for split, split_obj in split_data.items():
        if split in ['val', 'test']:
            continue
        mol_list = split_obj['mols']
        idx_list = np.array(split_obj['indices'])

        split_dir = os.path.join(save_dir, split)
        os.makedirs(split_dir, exist_ok=True)

        if max_mols_per_split is not None:
            mol_list = mol_list[:max_mols_per_split]
            idx_list = idx_list[:max_mols_per_split]

        num_mol = len(mol_list)
        print(f'[{split}] total molecules: {num_mol}')

        num_batches = (num_mol + batch_size - 1) // batch_size

        start = 0
        with tqdm(total=num_batches, desc=f'[{split}] processing', unit='batch') as pbar:
            while start < num_mol:
                end = min(start + batch_size, num_mol)
                batch_mols = mol_list[start:end]
                batch_indices = idx_list[start:end]

                # build heavy-atom inputs
                heavy_atoms_batch = []
                heavy_coords_batch = []
                aux_infos = []  # atom_types, positions, heavy_atom_mask
                for data in batch_mols:
                    atom_types = data[:, 0].astype(np.int16)  # np
                    positions = data[:, -3:].astype(np.float32)  # np
                    heavy_atom_mask = atom_types > 1  # np.bool
                    atom_symbols = fast_map_atomic_nb_to_symbol(atom_types, atom_lut)   # np.array of str
                    ha_symbols = atom_symbols[heavy_atom_mask]
                    ha_coords = positions[heavy_atom_mask]  # np.array (n_heavy,3)

                    heavy_atoms_batch.append(ha_symbols.tolist())
                    heavy_coords_batch.append(ha_coords.tolist())

                    aux_infos.append({
                        'atom_types': atom_types[:, None],  # [n_atom,1]
                        'positions': positions,             # [n_atom,3]
                        'heavy_atom_mask': heavy_atom_mask.astype(np.bool_),  # [n_atom]
                        'num_atoms': np.array(data.shape[0]),                 # [1]
                    })

                if len(heavy_atoms_batch) == 0:
                    start = end
                    pbar.update(1)
                    continue

                data_unimol = feature_extractor.transform_raw(heavy_atoms_batch, heavy_coords_batch)
                data_unimol = unimol_data_collate_fn(data_unimol)
                net_input = {k: v.to(device) for k, v in data_unimol.items()}
                with torch.no_grad():
                    outputs = repr_model(
                        **net_input,
                        return_repr=True,
                        return_atomic_reprs=True,
                        return_pair_reprs=True
                    )

                # reprs is a dict, every key has a lis. list length == len(batch_mols)
                keys_to_skip = {'atomic_symbol', 'atomic_coords'}  # skip useless outputs

                per_mol_repr = [dict() for _ in range(len(batch_mols))]
                for k, vals in outputs.items():
                    if k in keys_to_skip:
                        continue
                    assert len(vals) == len(batch_mols), f'reprs[{k}] batch size mismatch'
                    for i, v in enumerate(vals):
                        if isinstance(v, torch.Tensor):
                            v = v.detach().cpu().numpy()
                        per_mol_repr[i][k] = v

                for i in range(len(per_mol_repr)):
                    if 'pair_reprs' in per_mol_repr[i]:
                        v = per_mol_repr[i]['pair_reprs']  # shape [n_heavy, n_heavy, d]
                        n = v.shape[0]
                        diag_mask = ~torch.eye(n, dtype=torch.bool).flatten().numpy()  # [n*n]
                        v = v.reshape(-1, v.shape[-1])  # [n*n, d]
                        per_mol_repr[i]['pair_reprs'] = v
                        per_mol_repr[i]['pair_diag_mask'] = diag_mask

                # save iteratively.
                for i, aux in enumerate(aux_infos):
                    orig_idx = int(batch_indices[i])
                    file_path = os.path.join(split_dir, f'{orig_idx:06d}.npz')

                    save_dict = {}
                    save_dict.update(aux)              # atom_types, positions, heavy_atom_mask, num_atoms
                    save_dict.update(per_mol_repr[i])
                    np.savez_compressed(file_path, **save_dict)

                # Update processing bar.
                pbar.update(1)
                pbar.set_postfix({
                    'last_batch_size': len(batch_mols),
                    'saved_files': end
                })
                start = end

        print(f'[{split}] done, saved {num_mol} samples to {split_dir}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cuda_id', type=int, default=0,
                        help='CUDA Device ID')
    parser.add_argument('--model_size', default='1.1B', choices=['84m', '164m', '310m', '570m', '1.1B'])
    parser.add_argument('--save_dir', type=str,
                        default=str(_RELEASE_ROOT / 'pkgs/GeoLDM/data/geom'))
    parser.add_argument('--data_file', type=str, default=str(_RELEASE_ROOT / 'pkgs/GeoLDM/data/geom/geom_drugs_1.npy'))
    parser.add_argument('--val_proportion', type=float, default=0.1)
    parser.add_argument('--test_proportion', type=float, default=0.1)
    parser.add_argument('--batch_size', type=int, default=128)
    args = parser.parse_args()

    args.cuda = torch.cuda.is_available()
    device = torch.device(f'cuda:{args.cuda_id}' if args.cuda else 'cpu')
    split_data = load_split_data(args.data_file, val_proportion=args.val_proportion, test_proportion=args.test_proportion)
    dataset_info = geom_with_h

    preprocess_and_save_on_disk(
        split_data=split_data,
        dataset_info=geom_with_h,
        device=device,
        model_size=args.model_size,
        save_dir=args.save_dir,
        # max_mols_per_split=500, # for debug
        batch_size=args.batch_size
    )
