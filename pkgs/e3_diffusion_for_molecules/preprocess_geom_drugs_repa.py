"""Precompute UniMol representations for ``main_geom_drugs_repa.py``.

Run this only in an environment with UniMol2 and CUDA available.  Samples are
named by their immutable source molecule ID so the REPA training split can be
reconstructed from ``geom_drugs_1.npy`` and ``geom_permutation.npy``.
"""

import argparse
import os

import numpy as np
import torch
from torch.utils.data import Dataset

import build_geom_dataset
from configs.datasets_config import geom_with_h


class UniMolInputDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index], np.zeros(1, dtype=np.float32)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description='Precompute source-indexed UniMol representations for EDM GEOM-Drugs REPA.'
    )
    parser.add_argument('--data_file', type=str, default='./data/geom/geom_drugs_1.npy')
    parser.add_argument('--save_dir', type=str, default='./data/geom')
    parser.add_argument('--model_size', default='1.1B',
                        choices=['84m', '164m', '310m', '570m', '1.1B'])
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--cuda_id', type=int, default=0)
    parser.add_argument('--val_proportion', type=float, default=0.1)
    parser.add_argument('--test_proportion', type=float, default=0.1)
    parser.add_argument('--filter_molecule_size', type=int, default=None)
    parser.add_argument('--max_mols_per_split', type=int, default=None,
                        help='Optional debugging cap. Do not use for a full training run.')
    return parser


def load_source_molecules(data_file):
    raw = np.load(data_file)
    molecule_ids = raw[:, 0].astype(int)
    split_points = np.nonzero(molecule_ids[:-1] - molecule_ids[1:])[0] + 1
    return {index: molecule for index, molecule in enumerate(np.split(raw[:, 1:], split_points))}


def atomic_symbols(atom_numbers):
    table = dict(zip(geom_with_h['atomic_nb'], geom_with_h['atom_decoder']))
    unknown = sorted(set(int(number) for number in atom_numbers) - set(table))
    if unknown:
        raise ValueError(f'GEOM molecule contains atom numbers outside the EDM vocabulary: {unknown}')
    return [table[int(number)] for number in atom_numbers]


def infer_representations(atoms, coordinates, model_size, device, batch_size):
    """Lazy imports keep ``--help`` and local parser tests independent of UniMol."""
    from unimol_tools.data import DataHub
    from unimol_tools.models import UniMolV2Model
    from unimol_tools.tasks import Trainer

    datahub = DataHub(
        data={'atoms': atoms, 'coordinates': coordinates},
        task='repr',
        is_train=False,
        data_type='molecule',
        remove_hs=False,
        model_name='unimolv2',
        model_size=model_size,
        anomaly_clean=True,
        smiles_col='smiles',
    )
    model = UniMolV2Model(output_dim=1, model_size=model_size).to(device)
    model.eval()
    trainer = Trainer(task='repr', cuda=device, batch_size=batch_size)
    with torch.inference_mode():
        return trainer.inference(
            model,
            return_repr=True,
            return_atomic_reprs=True,
            return_pair_reprs=True,
            dataset=UniMolInputDataset(datahub.data['unimol_input']),
        )


def to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def process_split(source_molecules, source_indices, split, args, device):
    split_dir = os.path.join(args.save_dir, split)
    os.makedirs(split_dir, exist_ok=True)
    if args.max_mols_per_split is not None:
        source_indices = source_indices[:args.max_mols_per_split]

    for start in range(0, len(source_indices), args.batch_size):
        batch_indices = source_indices[start:start + args.batch_size]
        batch_molecules = [source_molecules[index] for index in batch_indices]
        atom_numbers = [molecule[:, 0].astype(np.int64) for molecule in batch_molecules]
        positions = [molecule[:, -3:].astype(np.float32) for molecule in batch_molecules]
        heavy_masks = [numbers > 1 for numbers in atom_numbers]
        atoms = [[symbol for symbol, is_heavy in zip(atomic_symbols(numbers), mask) if is_heavy]
                 for numbers, mask in zip(atom_numbers, heavy_masks)]
        heavy_coordinates = [coords[mask].tolist() for coords, mask in zip(positions, heavy_masks)]
        if any(len(atom_list) == 0 for atom_list in atoms):
            raise ValueError('GEOM-REPA preprocessing encountered a molecule without heavy atoms.')

        representations = infer_representations(
            atoms, heavy_coordinates, args.model_size, device, args.batch_size
        )
        required = {'atomic_reprs', 'pair_reprs', 'cls_repr'}
        missing = required.difference(representations)
        if missing:
            raise KeyError(f'UniMol inference did not return required representations: {sorted(missing)}')

        for local_index, source_index in enumerate(batch_indices):
            atomic_repr = to_numpy(representations['atomic_reprs'][local_index]).astype(np.float32)
            pair_repr = to_numpy(representations['pair_reprs'][local_index]).astype(np.float32)
            cls_repr = to_numpy(representations['cls_repr'][local_index]).astype(np.float32)
            heavy_count = int(heavy_masks[local_index].sum())
            if atomic_repr.shape[0] != heavy_count:
                raise ValueError(f'atomic_reprs length mismatch for source index {source_index}.')
            if pair_repr.shape[:2] != (heavy_count, heavy_count):
                raise ValueError(f'pair_reprs shape mismatch for source index {source_index}.')
            pair_diag_mask = ~np.eye(heavy_count, dtype=bool).reshape(-1)
            np.savez_compressed(
                os.path.join(split_dir, f'{int(source_index):06d}.npz'),
                source_idx=np.asarray(source_index, dtype=np.int64),
                atom_types=atom_numbers[local_index][:, None],
                positions=positions[local_index],
                heavy_atom_mask=heavy_masks[local_index],
                atomic_reprs=atomic_repr,
                pair_reprs=pair_repr.reshape(-1, pair_repr.shape[-1]),
                pair_diag_mask=pair_diag_mask,
                cls_repr=cls_repr,
            )
        print(f'[{split}] processed {min(start + len(batch_indices), len(source_indices))}/{len(source_indices)}')


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError('GEOM-REPA preprocessing requires CUDA and UniMol2.')
    device = torch.device(f'cuda:{args.cuda_id}')
    split_indices = build_geom_dataset.load_repa_split_indices(
        args.data_file,
        val_proportion=args.val_proportion,
        test_proportion=args.test_proportion,
        filter_size=args.filter_molecule_size,
    )
    source_molecules = load_source_molecules(args.data_file)
    for split in ('train', 'val', 'test'):
        process_split(source_molecules, split_indices[split], split, args, device)


if __name__ == '__main__':
    main()
