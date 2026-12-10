import msgpack
import os
import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, SequentialSampler
import argparse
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
                coords = np.array(conformer['xyz']).astype(float)        # n x 4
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
                    filter_size=None):
    from geom_data import load_geom_source
    molecules, splits = load_geom_source(
        conformation_file, val_proportion, test_proportion, filter_size)
    return tuple([molecules[i] for i in splits[key]] for key in ('train', 'val', 'test'))


def load_repa_split_indices(conformation_file, val_proportion=0.1, test_proportion=0.1,
                            filter_size=None):
    from geom_data import load_geom_source
    _, splits = load_geom_source(
        conformation_file, val_proportion, test_proportion, filter_size)
    return splits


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
        argsort = np.argsort(lengths)               # Sort by decreasing size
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


class GeomDrugsSourceDataset(Dataset):
    """Keep only source IDs and offsets in each worker; reopen raw coordinates lazily."""
    def __init__(self, source, source_indices, transform=None):
        self.source = source
        self.transform = transform
        indices = np.asarray(source_indices, dtype=np.int64)
        sizes = source.sizes[indices]
        order = np.argsort(sizes)
        self.source_indices = indices[order]
        self.split_indices = np.unique(np.sort(sizes), return_index=True)[1][1:]

    def __len__(self):
        return len(self.source_indices)

    def __getitem__(self, index):
        sample = self.source[int(self.source_indices[index])]
        return self.transform(sample) if self.transform else sample


class GeomDrugsProcessedDataset(Dataset):
    """Load precomputed UniMol representations indexed by source molecule ID."""

    def __init__(self, root_dir, split, source_indices, transform=None, source_molecules=None):
        self.transform = transform
        self.source_molecules = source_molecules
        self.split_dir = os.path.join(root_dir, split)
        if not os.path.isdir(self.split_dir):
            raise FileNotFoundError(f'Processed GEOM split directory not found: {self.split_dir}')

        expected = [f'{int(index):06d}.npz' for index in source_indices]
        missing = [name for name in expected if not os.path.isfile(os.path.join(self.split_dir, name))]
        if missing:
            preview = ', '.join(missing[:5])
            raise FileNotFoundError(
                f'{len(missing)} processed GEOM samples are missing from {self.split_dir}; '
                f'first missing files: {preview}'
            )
        self.files = expected
        # Size-aware sequential batching is unavailable without eagerly opening every .npz.
        self.split_indices = []

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        with np.load(os.path.join(self.split_dir, self.files[idx]), allow_pickle=False) as data:
            expected_source_index = int(os.path.splitext(self.files[idx])[0])
            if 'source_idx' in data and int(np.asarray(data['source_idx']).item()) != expected_source_index:
                raise ValueError(
                    f'source_idx in {self.files[idx]} does not match its source-indexed filename.'
                )
            sample = {key: torch.from_numpy(data[key]) for key in data.files}
        if self.source_molecules is not None:
            source = self.source_molecules[expected_source_index]
            atoms = sample['atom_types'].numpy().reshape(-1)
            positions = sample['positions'].numpy()
            if (not np.array_equal(atoms, source[:, 0])
                    or positions.shape != source[:, 1:].shape
                    or not np.allclose(positions, source[:, 1:], rtol=1e-6, atol=1e-6)
                    or not np.array_equal(sample['heavy_atom_mask'].numpy(), source[:, 0] > 1)):
                raise ValueError(f'Processed geometry in {self.files[idx]} differs from the raw GEOM source.')
        return self.transform(sample) if self.transform else sample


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

    # Obtain edges
    batch_size, n_nodes = atom_mask.size()
    edge_mask = atom_mask.unsqueeze(1) * atom_mask.unsqueeze(2)

    # mask diagonal
    diag_mask = ~torch.eye(edge_mask.size(1), dtype=torch.bool,
                           device=edge_mask.device).unsqueeze(0)
    edge_mask *= diag_mask

    # edge_mask = atom_mask.unsqueeze(1) * atom_mask.unsqueeze(2)
    batch['edge_mask'] = edge_mask.view(batch_size * n_nodes * n_nodes, 1)

    return batch


# Keep the public name used by older GEOM scripts.
collate_fn = data_collate_fn


def repa_collate_fn(batch):
    """Collate GEOM samples into the REPA contract consumed by ``train_test``."""
    batch = {prop: qm9_collate.batch_stack([mol[prop] for mol in batch])
             for prop in batch[0].keys()}

    required = {'atomic_reprs', 'pair_reprs', 'pair_diag_mask', 'cls_repr', 'heavy_atom_mask'}
    missing = required.difference(batch)
    if missing:
        raise KeyError(f'Processed GEOM REPA sample is missing fields: {sorted(missing)}')

    heavy_atom_mask = batch['heavy_atom_mask'].bool()
    heavy_atom_count = heavy_atom_mask.sum(dim=1)
    max_repr_atoms = batch['atomic_reprs'].shape[1]
    if int(heavy_atom_count.max()) > max_repr_atoms:
        raise ValueError(
            'atomic_reprs is shorter than the heavy-atom count. '
            'The precomputed UniMol representation is not aligned with this GEOM geometry.'
        )

    atom_indices = torch.arange(max_repr_atoms, device=heavy_atom_mask.device).unsqueeze(0)
    repr_atom_mask = atom_indices < heavy_atom_count.unsqueeze(1)
    batch['atomic_reprs'] = batch['atomic_reprs'][repr_atom_mask]
    batch['edge_reprs'] = batch['pair_reprs'][batch['pair_diag_mask'].bool()]

    heavy_pair_mask = heavy_atom_mask.unsqueeze(1) & heavy_atom_mask.unsqueeze(2)
    diagonal_mask = ~torch.eye(heavy_pair_mask.size(1), dtype=torch.bool,
                               device=heavy_pair_mask.device).unsqueeze(0)
    batch['repa_node_mask'] = heavy_atom_mask
    batch['repa_edge_mask'] = heavy_pair_mask & diagonal_mask
    batch.pop('pair_reprs')
    batch.pop('pair_diag_mask')

    atom_mask = batch['atom_mask'].bool()
    batch_size, n_nodes = atom_mask.shape
    edge_mask = atom_mask.unsqueeze(1) & atom_mask.unsqueeze(2)
    edge_mask &= ~torch.eye(n_nodes, dtype=torch.bool, device=atom_mask.device).unsqueeze(0)
    batch['edge_mask'] = edge_mask.view(batch_size * n_nodes * n_nodes, 1)
    return batch


class GeomDrugsDataLoader(DataLoader):
    def __init__(self, sequential, dataset, batch_size, shuffle, collate_fn=None,
                 num_workers=0, drop_last=False):

        if collate_fn is None:
            collate_fn = data_collate_fn

        if sequential:
            # This goes over the data sequentially, advantage is that it takes
            # less memory for smaller molecules, but disadvantage is that the
            # model sees very specific orders of data.
            assert not shuffle
            sampler = SequentialSampler(dataset)
            batch_sampler = CustomBatchSampler(sampler, batch_size, drop_last,
                                               dataset.split_indices)
            super().__init__(dataset, batch_sampler=batch_sampler, collate_fn=collate_fn,
                             num_workers=num_workers)

        else:
            # Dataloader goes through data randomly and pads the molecules to
            # the largest molecule size.
            super().__init__(dataset, batch_size, shuffle=shuffle,
                             collate_fn=collate_fn, num_workers=num_workers,
                             drop_last=drop_last)


class GeomDrugsTransform(object):
    def __init__(self, dataset_info, include_charges, device, sequential):
        self.atomic_number_list = torch.Tensor(dataset_info['atomic_nb'])[None, :]
        self.device = device
        self.include_charges = include_charges
        self.sequential = sequential

    def __call__(self, data):
        n = data.shape[0]
        new_data = {}
        new_data['positions'] = torch.from_numpy(np.array(data[:, -3:]))
        atom_types = torch.from_numpy(data[:, 0].astype(int)[:, None])
        one_hot = atom_types == self.atomic_number_list
        new_data['one_hot'] = one_hot
        if self.include_charges:
            new_data['charges'] = torch.zeros(n, 1, device=self.device)
        else:
            new_data['charges'] = torch.zeros(0, device=self.device)
        new_data['atom_mask'] = torch.ones(n, device=self.device)

        if self.sequential:
            edge_mask = torch.ones((n, n), device=self.device)
            edge_mask[~torch.eye(edge_mask.shape[0], dtype=torch.bool)] = 0
            new_data['edge_mask'] = edge_mask.flatten()
        return new_data


class GeomDrugsTransformForREPA(object):
    """Build EDM geometry tensors while retaining precomputed UniMol fields."""

    def __init__(self, dataset_info, include_charges, device, sequential):
        self.atomic_number_list = torch.tensor(dataset_info['atomic_nb']).view(1, -1)
        self.include_charges = include_charges
        self.sequential = sequential

    def __call__(self, data):
        new_data = dict(data)
        atom_types = new_data['atom_types'].long()
        n_atoms = atom_types.shape[0]
        new_data['positions'] = new_data['positions'].float()
        new_data['one_hot'] = atom_types == self.atomic_number_list
        new_data['atom_mask'] = torch.ones(n_atoms, dtype=torch.bool)
        new_data['heavy_atom_mask'] = new_data['heavy_atom_mask'].bool()
        if self.include_charges:
            new_data['charges'] = torch.zeros(n_atoms, 1)
        else:
            new_data['charges'] = torch.zeros(0)
        if self.sequential:
            new_data['edge_mask'] = torch.eye(n_atoms, dtype=torch.bool).flatten()
        return new_data


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--conformations", type=int, default=30,
                        help="Max number of conformations kept for each molecule.")
    parser.add_argument("--remove_h", action='store_true', help="Remove hydrogens from the dataset.")
    parser.add_argument("--data_dir", type=str, default='./data/geom/')
    parser.add_argument("--data_file", type=str, default="drugs_crude.msgpack")
    args = parser.parse_args()
    extract_conformers(args)
