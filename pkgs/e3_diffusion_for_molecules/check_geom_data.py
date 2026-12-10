"""CPU-only preflight for shared EDM/GeoLDM Drugs data (no model inference)."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from geom_data import geom_data_manifest, load_geom_source


def check_data(args):
    molecules, splits = load_geom_source(
        args.geom_data_file, args.val_proportion, args.test_proportion, args.filter_molecule_size)
    report = {
        'source': str(Path(args.geom_data_file).resolve()),
        'manifest': geom_data_manifest(args),
        'source_conformers': len(molecules),
        'split_counts': {key: len(ids) for key, ids in splits.items()},
        'split_source_ids_sha256': {
            key: hashlib.sha256(np.asarray(ids, dtype='<i8').tobytes()).hexdigest()
            for key, ids in splits.items()},
    }
    if args.compare_data_file:
        other = argparse.Namespace(**vars(args))
        other.geom_data_file = args.compare_data_file
        if geom_data_manifest(other) != report['manifest']:
            raise ValueError('EDM and GeoLDM source/permutation files are not identical.')
        report['geoldm_source_and_permutation_identical'] = True
    if args.repa_root:
        from build_geom_dataset import (GeomDrugsProcessedDataset, GeomDrugsTransformForREPA,
                                        repa_collate_fn)
        from configs.datasets_config import geom_with_h
        from main_geom_drugs_repa import build_arg_parser, validate_repa_batch
        data = GeomDrugsProcessedDataset(
            args.repa_root, 'train', splits['train'],
            transform=GeomDrugsTransformForREPA(geom_with_h, False, 'cpu', False),
            source_molecules=molecules)
        # All expected filenames are checked; sample evenly across the full train split.
        indices = np.unique(np.linspace(0, len(data) - 1, min(args.check_train_samples, len(data)), dtype=int))
        for index in indices:
            validate_repa_batch(repa_collate_fn([data[int(index)]]), build_arg_parser().parse_args([]))
        report['train_npz_expected_files_present'] = len(data)
        report['train_geometry_and_teacher_samples_checked'] = len(indices)
        report['train_sampled_source_ids'] = [splits['train'][int(i)] for i in indices]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geom_data_file', default='./data/geom/geom_drugs_1.npy')
    parser.add_argument('--compare_data_file')
    parser.add_argument('--repa_root')
    parser.add_argument('--check_train_samples', type=int, default=8)
    parser.add_argument('--val_proportion', type=float, default=.1)
    parser.add_argument('--test_proportion', type=float, default=.1)
    parser.add_argument('--filter_molecule_size', type=int, default=None)
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.check_train_samples < 1:
        parser.error('--check_train_samples must be positive')
    report = check_data(args)
    serialized = json.dumps(report, indent=2)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(serialized + '\n')
    print(serialized)


if __name__ == '__main__':
    main()
