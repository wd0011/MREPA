"""Run paired Drugs CKNNA and atom/bond probes using the existing QM9 cores."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .data import LEVELS, SPLITS, analysis_code_hash, file_sha256, load_manifest, load_record, new_directory, write_json
from results_analysis.representation_analysis.shared.metrics import cknna
from results_analysis.representation_analysis.shared.probes import ProbeConfig, compact_classification_labels, fit_probe

MODEL_NAMES = ('edm/baseline', 'edm/mrepa', 'geoldm/baseline', 'geoldm/mrepa')
NOISE_SEEDS = (0, 1, 2)
PROBE_SEEDS = (0, 1, 2)


def validate_records(records, manifest_id, model_names):
    indexed, identities, layouts = {}, {}, {}
    for directory, record in records:
        name = f"{record['backbone']}/{record['variant']}"
        if name not in model_names:
            continue
        if record.get('artifact') != 'geom_drugs_raw_features' or record['manifest_id'] != manifest_id:
            raise ValueError('Feature artifact/manifest identity mismatch')
        if record['checkpoint_status'] != 'loaded_strict' or record['layers'] != [1, 2, 3, 4]:
            raise ValueError('Require strict checkpoint loading and complete L1-L4')
        if record['timestep'] != .1 or record['noise_seed'] not in NOISE_SEEDS:
            raise ValueError('Main Drugs protocol requires t=.1 and noise seeds 0/1/2')
        identity = tuple(record[k] for k in ('checkpoint_sha256', 'args_sha256', 'package_code_sha256', 'analysis_code_sha256'))
        if name in identities and identities[name] != identity:
            raise ValueError(f'Mixed checkpoint/args/code within {name}')
        identities[name] = identity
        layout_key = (record['purpose'], record['split'])
        layout = tuple(record[k] for k in ('batch_size', 'molecule_order_sha256', 'data_seed', 'analysis_code_sha256'))
        if layout_key in layouts and layouts[layout_key] != layout:
            raise ValueError('Unpaired molecule order, batch layout or analysis code across runs')
        layouts[layout_key] = layout
        key = (name, record['noise_seed'], record['purpose'], record['split'])
        if key in indexed:
            raise ValueError(f'Duplicate feature source for {key}')
        indexed[key] = (Path(directory), record)
    expected = {(name, seed, purpose, split) for name in model_names for seed in NOISE_SEEDS
                for purpose, split in [('cknna', 'test'), ('probe', 'train'), ('probe', 'valid'), ('probe', 'test')]}
    if set(indexed) != expected:
        raise ValueError(f'Incomplete/unexpected feature coverage; missing={sorted(expected - set(indexed))}, extra={sorted(set(indexed) - expected)}')
    return indexed


def load_matrix(directory, level, layer=None):
    name = f'L{layer}_{level}' if layer is not None else level
    value = np.load(Path(directory) / f'{name}.npy', mmap_mode='r', allow_pickle=False)
    if value.ndim != 2 or not np.isfinite(value).all():
        raise ValueError(f'Invalid matrix {directory}/{name}')
    return torch.from_numpy(np.array(value, copy=True))


def summarize(rows):
    """First average probe optimizer seeds; then report SD across noise realizations."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (row['model'], row['analysis'], row['layer'], row['level'])
        value = row['score'] if row['analysis'] == 'cknna' else row['result']['test']['accuracy']
        groups[key][row['noise_seed']].append(value)
    output = []
    for (model, analysis, layer, level), by_noise in sorted(groups.items()):
        if set(by_noise) != set(NOISE_SEEDS):
            raise ValueError('Missing noise repetitions in summary')
        expected_count = 1 if analysis == 'cknna' else len(PROBE_SEEDS)
        if any(len(values) != expected_count for values in by_noise.values()):
            raise ValueError('Missing optimizer repetitions in summary')
        means = [float(np.mean(by_noise[s])) for s in NOISE_SEEDS]
        output.append({'model': model, 'analysis': analysis, 'layer': layer, 'level': level,
                       'metric': 'cknna' if analysis == 'cknna' else 'accuracy',
                       'noise_means': dict(zip(map(str, NOISE_SEEDS), means)),
                       'mean': float(np.mean(means)), 'std_noise_ddof1': float(np.std(means, ddof=1)),
                       'n_noise': 3, 'n_probe_seeds_per_noise': expected_count if analysis == 'probe' else 0})
    return output


def paired_differences(summary):
    lookup = {(s['model'], s['analysis'], s['layer'], s['level']): s for s in summary}
    output = []
    for backbone in ('edm', 'geoldm'):
        for analysis in ('cknna', 'probe'):
            for layer in range(1, 5):
                for level in LEVELS:
                    base = lookup.get((f'{backbone}/baseline', analysis, layer, level))
                    repa = lookup.get((f'{backbone}/mrepa', analysis, layer, level))
                    if base is None or repa is None:
                        continue
                    values = [repa['noise_means'][str(seed)] - base['noise_means'][str(seed)] for seed in NOISE_SEEDS]
                    output.append({'backbone': backbone, 'analysis': analysis, 'layer': layer, 'level': level,
                        'difference': 'mrepa_minus_baseline', 'unit': 'accuracy_fraction' if analysis == 'probe' else 'cknna',
                        'noise_differences': dict(zip(map(str, NOISE_SEEDS), values)),
                        'mean': float(np.mean(values)), 'std_noise_ddof1': float(np.std(values, ddof=1))})
    return output


def run(args):
    if str(args.device).startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    device = torch.device(args.device)
    manifest = load_manifest(args.manifest)
    if manifest['probe_issues']:
        raise ValueError(f"Probe labels failed preflight: {manifest['probe_issues']}")
    target_record = load_record(args.targets)
    if (target_record.get('artifact') != 'geom_drugs_cknna_targets'
            or target_record['manifest_id'] != manifest['manifest_id']):
        raise ValueError('Teacher target identity mismatch')
    discovered = []
    for path in sorted(args.features_root.rglob('record.json')):
        discovered.append((path.parent, load_record(path.parent)))
    indexed = validate_records(discovered, manifest['manifest_id'], args.models)
    out = new_directory(args.out)
    rows = []
    for name in args.models:
        for seed in NOISE_SEEDS:
            alignment_dir, _ = indexed[name, seed, 'cknna', 'test']
            for layer in range(1, 5):
                for level in LEVELS:
                    common = {'model': name, 'noise_seed': seed, 'layer': layer, 'level': level}
                    features = load_matrix(alignment_dir, level, layer)
                    targets = load_matrix(args.targets, level)
                    expected = len(manifest['rows']['cknna/test'][level]['row_ids'])
                    if len(features) != expected or len(targets) != expected or expected > 10000:
                        raise ValueError('CKNNA row count differs from frozen <=10000-row cohort')
                    score = cknna(features.to(device), targets.to(device), k=10, max_samples=10000, seed=0)
                    rows.append({**common, 'analysis': 'cknna', 'score': score, 'n_rows': expected, 'k': 10})
                    del features, targets
                    xs, ys = [], []
                    for split in SPLITS:
                        directory, _ = indexed[name, seed, 'probe', split]
                        x = load_matrix(directory, level, layer)
                        y = torch.from_numpy(manifest['rows'][f'probe/{split}'][level]['labels'].copy())
                        if len(x) != len(y):
                            raise ValueError('Probe row count differs from frozen cohort')
                        if level == 'edge':
                            x, y = x[y > 0], y[y > 0]
                        xs.append(x)
                        ys.append(y)
                    train_y, valid_y, test_y, classes = compact_classification_labels(*ys)
                    for probe_seed in PROBE_SEEDS:
                        config = ProbeConfig(task='classification', num_classes=classes, seed=probe_seed,
                                             epochs=args.probe_epochs, selection_metric='accuracy')
                        result = fit_probe(xs[0], train_y, xs[1], valid_y, xs[2], test_y, config=config, device=device)
                        rows.append({**common, 'analysis': 'probe', 'label': 'atom_type' if level == 'node' else 'bond_type',
                                     'probe_seed': probe_seed, 'class_values': torch.unique(ys[0]).tolist(),
                                     'split_rows': dict(zip(SPLITS, map(len, ys))), 'result': result})
                        print(f'[probe] {name} noise={seed} L{layer} {level} seed={probe_seed} test={result["test"]}', flush=True)
                    del xs, ys
                    write_json(out / 'progress.json', rows)
    result = {'protocol': manifest['protocol'], 'manifest_id': manifest['manifest_id'],
              'analysis_code_sha256': analysis_code_hash(),
              'targets_record_sha256': file_sha256(args.targets / 'record.json'),
              'feature_records': {str(directory): {'record_sha256': file_sha256(directory / 'record.json'),
                 'checkpoint_sha256': record['checkpoint_sha256'], 'args_sha256': record['args_sha256'],
                 'training_alignment_types': record['training_alignment_types'],
                 'training_data_binding': record['training_data_binding']}
                  for directory, record in indexed.values()},
              'uncertainty': 'SD over three noise realizations after averaging three probe optimization seeds; not independent model trainings',
              'probe_epochs': args.probe_epochs, 'rows': rows, 'summary': summarize(rows),
              'paired_differences': paired_differences(summarize(rows))}
    write_json(out / 'results.json', result)
    print(f'Completed {len(rows)} metric/probe rows: {out / "results.json"}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--targets', type=Path, required=True)
    parser.add_argument('--features-root', type=Path, required=True)
    parser.add_argument('--models', nargs='+', choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--probe-epochs', type=int, default=90)
    run(parser.parse_args(argv))


if __name__ == '__main__':
    main()
