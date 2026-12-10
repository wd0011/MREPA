"""Encode only the frozen CKNNA cohort with UniMol2; probes need no teacher."""
from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import (LEVELS, SYMBOLS, RowWriter, analysis_code_hash, file_sha256, group_rows,
                   load_manifest, new_directory, source_from_manifest, write_json)


class UniMolInputs(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index], np.zeros(1, dtype=np.float32)


def selected_targets(molecule, rows, level, atomic, pair):
    heavy = int((molecule[:, 0] > 1).sum())
    atomic = np.asarray(atomic)
    pair = np.asarray(pair)
    if atomic.ndim != 2 or atomic.shape[0] != heavy:
        raise ValueError('UniMol atomic rows do not match input heavy atoms')
    if pair.ndim == 2 and pair.shape[0] == heavy * heavy:
        pair = pair.reshape(heavy, heavy, -1)
    if pair.ndim != 3 or pair.shape[:2] != (heavy, heavy):
        raise ValueError('UniMol pair rows do not match input heavy atom order')
    return atomic[rows[:, 1]] if level == 'node' else pair[rows[:, 1], rows[:, 2]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        raise ValueError('batch-size must be positive')
    manifest = load_manifest(args.manifest)
    source = source_from_manifest(manifest, args.source)
    rows = {level: manifest['rows']['cknna/test'][level]['row_ids'] for level in LEVELS}
    groups = {level: group_rows(rows[level]) for level in LEVELS}
    ids = sorted(set().union(*(set(g) for g in groups.values())))
    out = new_directory(args.out)

    # Same custom-conformer heavy-only UniMol2 input path as the QM9 reference exporter.
    from unimol_tools.data import DataHub
    from unimol_tools.models import UniMolV2Model
    from unimol_tools.tasks import Trainer
    model = UniMolV2Model(output_dim=1, model_size='1.1B').to(args.device).eval()
    weights = Path(model.pretrain_path).resolve()
    weights_hash = file_sha256(weights)  # Actual encoder path, never inferred from a directory name.
    trainer = Trainer(task='repr', cuda=torch.device(args.device), batch_size=args.batch_size)
    writer = RowWriter(out, {level: len(rows[level]) for level in LEVELS})
    for start in range(0, len(ids), args.batch_size):
        selected = ids[start:start + args.batch_size]
        molecules = [source[i] for i in selected]
        heavy = [m[m[:, 0] > 1] for m in molecules]
        atoms = [[SYMBOLS[int(z)] for z in m[:, 0]] for m in heavy]
        coordinates = [m[:, 1:].astype(np.float32).tolist() for m in heavy]
        hub = DataHub(data={'atoms': atoms, 'coordinates': coordinates}, task='repr', is_train=False,
            data_type='molecule', remove_hs=False, model_name='unimolv2', model_size='1.1B',
            anomaly_clean=True, smiles_col='smiles')
        if len(hub.data['unimol_input']) != len(selected):
            raise ValueError('UniMol preprocessing changed molecule count')
        with torch.inference_mode():
            result = trainer.inference(model, dataset=UniMolInputs(hub.data['unimol_input']),
                return_repr=True, return_atomic_reprs=True, return_pair_reprs=True)
        if len(result['atomic_reprs']) != len(selected) or len(result['pair_reprs']) != len(selected):
            raise ValueError('UniMol output count differs from fixed input order')
        for local, source_id in enumerate(selected):
            def array(value):
                return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
            atomic, pair = array(result['atomic_reprs'][local]), array(result['pair_reprs'][local])
            for level in LEVELS:
                positions = groups[level].get(source_id)
                if positions is not None:
                    writer.add(level, positions, selected_targets(molecules[local], rows[level][positions],
                                                                 level, atomic, pair))
        print(f'[targets] {min(start + args.batch_size, len(ids))}/{len(ids)} molecules', flush=True)
    record = {'artifact': 'geom_drugs_cknna_targets', 'manifest_id': manifest['manifest_id'],
              'data_identity': manifest['data_identity'], 'encoder': 'unimolv2_1.1B',
              'weights_path': str(weights), 'weights_sha256': weights_hash,
              'unimol_tools_version': version('unimol_tools'),
              'preprocessing': 'custom_clean_float32_conformer_heavy_only_no_h_removal',
              'analysis_code_sha256': analysis_code_hash(),
              'files': writer.finish(LEVELS)}
    write_json(out / 'record.json', record)


if __name__ == '__main__':
    main()
