
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
import msgpack
import os
import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
import argparse
from unimol_tools.utils import pad_1d_tokens, pad_2d, pad_coords

from qm9.data import collate as qm9_collate


def extract_conformers(args):
    drugs_file = os.path.join(args.data_dir, args.data_file)
    save_file = f"geom_drugs_{'no_h_' if args.remove_h else ''}{args.conformations}"
    smiles_list_file = 'geom_drugs_smiles.txt'
    number_atoms_file = f"geom_drugs_n_{'no_h_' if args.remove_h else ''}{args.conformations}"

    unpacker = msgpack.Unpacker(open(drugs_file, "rb"))

    all_smiles = []
    all_number_atoms = []
    dataset_conformers = []
    mol_id = 0
    for i, drugs_1k in enumerate(unpacker):
        print(f"Unpacking file {i}...")
        for smiles, all_info in drugs_1k.items():
            all_smiles.append(smiles)
            conformers = all_info['conformers']
            # Get the energy of each conformer. Keep only the lowest values
            all_energies = []
            for conformer in conformers:
                all_energies.append(conformer['totalenergy'])
            all_energies = np.array(all_energies)
            argsort = np.argsort(all_energies)
            lowest_energies = argsort[:args.conformations]
            for id in lowest_energies:
                conformer = conformers[id]
                coords = np.array(conformer['xyz']).astype(float)  # n x 4
                if args.remove_h:
                    mask = coords[:, 0] != 1.0
                    coords = coords[mask]
                n = coords.shape[0]
                all_number_atoms.append(n)
                mol_id_arr = mol_id * np.ones((n, 1), dtype=float)
                id_coords = np.hstack((mol_id_arr, coords))

                dataset_conformers.append(id_coords)
                mol_id += 1

    print("Total number of conformers saved", mol_id)
    all_number_atoms = np.array(all_number_atoms)
    dataset = np.vstack(dataset_conformers)

    print("Total number of atoms in the dataset", dataset.shape[0])
    print("Average number of atoms per molecule", dataset.shape[0] / mol_id)

    # Save conformations
    np.save(os.path.join(args.data_dir, save_file), dataset)
    # Save SMILES
    with open(os.path.join(args.data_dir, smiles_list_file), 'w') as f:
        for s in all_smiles:
            f.write(s)
            f.write('\n')

    # Save number of atoms per conformation
    np.save(os.path.join(args.data_dir, number_atoms_file), all_number_atoms)
    print("Dataset processed.")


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
    if return_indices:
        val_indices = perm[:val_index]
        test_indices = perm[val_index:test_index]
        train_indices = perm[test_index:]
        return {
            'train': train_indices,
            'val': val_indices,
            'test': test_indices
        }
    # val_data, test_data, train_data = np.split(data_list, [val_index, test_index])
    val_data = data_list[:val_index]
    test_data = data_list[val_index:test_index]
    train_data = data_list[test_index:]
    return train_data, val_data, test_data


class GeomDrugsProcessedDataset(Dataset):
    """
    从 `root_dir/split/*.npz` 按文件名顺序加载分子数据。
    每个样本是一个 dict，键为保存时的所有字段：
        atom_types, positions, heavy_atom_mask, reprs相关字段...
    """

    def __init__(self, root_dir, split, split_indices, transform=None):
        """
        root_dir: e.g. <data-root>/geom/processed
        split: 'train' / 'val' / 'test'
        """
        self.transform = transform
        self.split_dir = os.path.join(root_dir, split)
        assert os.path.isdir(self.split_dir), f"{self.split_dir} not found"
        self.files = sorted(
            f for f in os.listdir(self.split_dir)
            if f.endswith(".npz")
        )
        if len(self.files) == 0:
            raise RuntimeError(f"No .npz files in {self.split_dir}")

        files_set = set([int(fn.split('.')[0]) for fn in self.files])
        if not all(x in files_set for x in split_indices):
            missing = {x for x in split_indices if x not in files_set}
            raise ValueError(f"Missing data indices: {missing} in {split}")

        split_indices_set = set(split_indices)
        self.files = [
            fn for fn in self.files
            if int(fn.split('.')[0]) in split_indices_set
        ]
        # Retain the source indices for this split.
        self.split_indices = split_indices

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_name = self.files[idx]
        path = os.path.join(self.split_dir, file_name)
        with np.load(path, allow_pickle=True) as data:
            # 转成 dict[str, torch.Tensor]
            sample = {}
            for k in data.files:
                arr = data[k]
                # Preserve the dtype stored in the NumPy array.
                sample[k] = torch.from_numpy(arr)

        if self.transform:
            sample = self.transform(sample)
        return sample


class GeomDrugsDataset(Dataset):
    def __init__(self, data_list, transform=None):
        """
        Args:
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.transform = transform

        # Sort the data list by size
        lengths = [s.shape[0] for s in data_list]
        argsort = np.argsort(lengths)  # Sort by decreasing size
        self.data_list = [data_list[i] for i in argsort]
        # Store indices where the size changes
        self.split_indices = np.unique(np.sort(lengths), return_index=True)[1][1:]

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        sample = self.data_list[idx]
        if self.transform:
            sample = self.transform(sample)
        return sample


class CustomBatchSampler(BatchSampler):
    """ Creates batches where all sets have the same size. """

    def __init__(self, sampler, batch_size, drop_last, split_indices):
        super().__init__(sampler, batch_size, drop_last)
        self.split_indices = split_indices

    def __iter__(self):
        batch = []
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size or idx + 1 in self.split_indices:
                yield batch
                batch = []
        if len(batch) > 0 and not self.drop_last:
            yield batch

    def __len__(self):
        count = 0
        batch = 0
        for idx in self.sampler:
            batch += 1
            if batch == self.batch_size or idx + 1 in self.split_indices:
                count += 1
                batch = 0
        if batch > 0 and not self.drop_last:
            count += 1
        return count


def data_collate_fn(batch):
    batch = {prop: qm9_collate.batch_stack([mol[prop] for mol in batch])
             for prop in batch[0].keys()}
    atom_mask = batch['atom_mask']

    # Obtain edges (use bool to save memory: 1 byte vs 4 bytes per element)
    batch_size, n_nodes = atom_mask.size()
    atom_mask_bool = atom_mask.bool()
    edge_mask = atom_mask_bool.unsqueeze(1) & atom_mask_bool.unsqueeze(2)

    # mask diagonal
    diag_mask = ~torch.eye(n_nodes, dtype=torch.bool,
                           device=edge_mask.device).unsqueeze(0)
    edge_mask = edge_mask & diag_mask

    batch['edge_mask'] = edge_mask.view(batch_size * n_nodes * n_nodes, 1)

    return batch


def fetch_heavy_atom_info(atoms, coords, masks):
    atoms = [a for a, m in zip(atoms, masks) if m]
    coords = [c for c, m in zip(coords, masks) if m]
    return atoms, coords


def repa_collate_fn(batch):
    """
    Collate function for REPA models with auto-detection of precomputed representations.
    
    If batch contains precomputed representations (atomic_reprs, pair_reprs, cls_repr),
    they will be used directly. Otherwise, unimol data will be generated for dynamic
    representation extraction during training.
    """

    batch = {prop: qm9_collate.batch_stack([mol[prop] for mol in batch])
             for prop in batch[0].keys()}

    heavy_atom_num = torch.sum(batch['heavy_atom_mask'], dim=1)
    atom_mask_on_heavy_atom = torch.arange(batch['atomic_reprs'].shape[1]).unsqueeze(0) < heavy_atom_num.unsqueeze(1)
    batch['atomic_reprs'] = batch['atomic_reprs'][atom_mask_on_heavy_atom]

    ## edge reprs
    batch['edge_reprs'] = batch['pair_reprs'][batch['pair_diag_mask']]

    # ## pair mask
    heavy_atom_pair_mask = batch['heavy_atom_mask'].unsqueeze(1) * batch['heavy_atom_mask'].unsqueeze(2)
    # batch['heavy_atom_pair_mask'] = heavy_atom_pair_mask.view(-1, 1)

    # ## edge mask
    heavy_atom_edge_diag_mask = ~torch.eye(heavy_atom_pair_mask.size(1), dtype=torch.bool).unsqueeze(0)
    heavy_atom_edge_mask = heavy_atom_pair_mask * heavy_atom_edge_diag_mask
    batch['heavy_atom_edge_mask'] = heavy_atom_edge_mask
    batch.pop('pair_reprs')
    batch.pop('pair_diag_mask')
    atom_mask = batch['atom_mask']
    # Obtain edges (use bool to save memory: 1 byte vs 4 bytes per element)
    batch_size, n_nodes = atom_mask.size()
    atom_mask_bool = atom_mask.bool()
    edge_mask = atom_mask_bool.unsqueeze(1) & atom_mask_bool.unsqueeze(2)
    # mask diagonal
    diag_mask = ~torch.eye(n_nodes, dtype=torch.bool,
                           device=edge_mask.device).unsqueeze(0)
    edge_mask = edge_mask & diag_mask
    batch['edge_mask'] = edge_mask.view(batch_size * n_nodes * n_nodes, 1)
    return batch


class GeomDrugsDataLoader(DataLoader):
    def __init__(self, sequential, dataset, batch_size, shuffle, num_workers, collate_fn=None, drop_last=False,
                 use_ddp=False):

        if sequential:
            # This goes over the data sequentially, advantage is that it takes
            # less memory for smaller molecules, but disadvantage is that the
            # model sees very specific orders of data.
            assert not shuffle
            if use_ddp:
                # For DDP with sequential, use DistributedSampler
                sampler = DistributedSampler(dataset, shuffle=False)
                batch_sampler = CustomBatchSampler(sampler, batch_size, drop_last,
                                                   dataset.split_indices)
            else:
                sampler = SequentialSampler(dataset)
                batch_sampler = CustomBatchSampler(sampler, batch_size, drop_last,
                                                   dataset.split_indices)
            super().__init__(dataset, batch_sampler=batch_sampler, num_workers=num_workers, pin_memory=True,
                             collate_fn=collate_fn)

        else:
            # Dataloader goes through data randomly and pads the molecules to
            # the largest molecule size.
            if use_ddp:
                # For DDP, use DistributedSampler instead of shuffle
                sampler = DistributedSampler(dataset, shuffle=shuffle)
                super().__init__(dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers,
                                 pin_memory=True, collate_fn=collate_fn, drop_last=drop_last)
            else:
                super().__init__(dataset, batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True,
                                 collate_fn=collate_fn, drop_last=drop_last)


class GeomDrugsTransform(object):
    def __init__(self, dataset_info, include_charges, device, sequential):
        self.atomic_number_list = torch.Tensor(dataset_info['atomic_nb'])[None, :]
        self.device = device
        self.include_charges = include_charges
        self.sequential = sequential

    def __call__(self, data):
        n = data.shape[0]
        new_data = {}
        new_data['positions'] = torch.from_numpy(data[:, -3:])
        atom_types = torch.from_numpy(data[:, 0].astype(int)[:, None])
        one_hot = atom_types == self.atomic_number_list
        new_data['one_hot'] = one_hot
        # if self.include_charges:
        #     new_data['charges'] = torch.zeros(n, 1, device=self.device)
        # else:
        #     new_data['charges'] = torch.zeros(0, device=self.device)
        # new_data['atom_mask'] = torch.ones(n, device=self.device)
        if self.include_charges:
            new_data['charges'] = torch.zeros(n, 1)
        else:
            new_data['charges'] = torch.zeros(0)
        new_data['atom_mask'] = torch.ones(n, dtype=torch.bool)

        if self.sequential:
            edge_mask = torch.eye(n, dtype=torch.bool)
            new_data['edge_mask'] = edge_mask.flatten()
        return new_data


class GeomDrugsTransformForREPA(object):
    def __init__(self, dataset_info, include_charges, device, sequential):
        self.atomic_number_list = torch.Tensor(dataset_info['atomic_nb'])[None, :]
        self.device = device
        self.include_charges = include_charges
        self.sequential = sequential
        self.atomic_nb = dataset_info['atomic_nb']
        self.atom_decoder = dataset_info['atom_decoder']

    def __call__(self, data):
        n = data['atom_types'].shape[0]
        one_hot = data['atom_types'] == self.atomic_number_list
        data['one_hot'] = one_hot
        if self.include_charges:
            data['charges'] = torch.zeros(n, 1)
        else:
            data['charges'] = torch.zeros(0)
        data['atom_mask'] = torch.ones(n, dtype=torch.bool)
        if self.sequential:
            edge_mask = torch.eye(n, dtype=torch.bool)
            data['edge_mask'] = edge_mask.flatten()
        return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--conformations", type=int, default=1,
                        help="Max number of conformations kept for each molecule.")
    parser.add_argument("--remove_h", action='store_true', help="Remove hydrogens from the dataset.")
    parser.add_argument("--data_dir", type=str,
                        default=str(_RELEASE_ROOT / 'pkgs/GeoLDM/data/geom/'))
    parser.add_argument("--data_file", type=str, default="drugs_crude.msgpack")
    args = parser.parse_args()
    extract_conformers(args)
