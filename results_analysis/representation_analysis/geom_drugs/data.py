"""Freeze source-bound, row-uniform Drugs cohorts before reading model features."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from pkgs.e3_diffusion_for_molecules.geom_data import load_geom_source, geom_data_manifest, file_sha256
from pkgs.e3_diffusion_for_molecules.configs.datasets_config import geom_with_h
from pkgs.e3_diffusion_for_molecules.qm9 import bond_analyze
from results_analysis.representation_analysis.shared.sampling import _candidate_rows, _stable_score, _lexicographic_rows

PROTOCOL = 'geom_drugs_node_edge_eight_elements_v2'
ALLOWED_ATOMIC_NUMBERS = (6, 7, 8, 9, 15, 16, 17, 35)
LEVELS = ('node', 'edge')
SPLITS = ('train', 'valid', 'test')
SYMBOLS = dict(zip(geom_with_h['atomic_nb'], geom_with_h['atom_decoder']))


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temp.replace(path)


def new_directory(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f'Refusing to overwrite existing artifacts: {path}. Use a new run directory.')
    path.mkdir(parents=True, exist_ok=True)
    return path


def analysis_code_hash():
    root = Path(__file__).resolve().parents[1]
    paths = sorted((root / 'geom_drugs').glob('*.py')) + [
        root / 'shared' / f'{name}.py' for name in ('sampling', 'metrics', 'probes', 'labels')]
    paths.append(root / 'extractors' / 'edm_geoldm_common.py')
    return json_hash({str(p.relative_to(root)): file_sha256(p) for p in paths})


def select_rows_streaming(ids, counts, level, cap, seed=0, chunk_molecules=128, allowed_ordinals=None):
    """Same QM9 row scores over the entire split, bounded candidate memory.

    Ties use lexicographic row identity, independent of chunk boundaries.
    No feature values or cached-target availability influence this selection.
    """
    if level not in LEVELS or cap <= 0 or chunk_molecules <= 0:
        raise ValueError('Require node/edge, positive row cap and chunk size.')
    ids, counts = np.asarray(ids, dtype=np.int64), np.asarray(counts, dtype=np.int64)
    if ids.shape != counts.shape or len(np.unique(ids)) != len(ids) or np.any(counts < 0):
        raise ValueError('Require unique molecule IDs and matching nonnegative heavy counts.')
    if allowed_ordinals is not None:
        if len(allowed_ordinals) != len(ids):
            raise ValueError('Allowed heavy ordinals must correspond to every source ID')
        allowed_ordinals = [np.asarray(v, dtype=np.int64) for v in allowed_ordinals]
        for h, indices in zip(counts, allowed_ordinals):
            if (indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= h)
                    or np.any(np.diff(indices) <= 0)):
                raise ValueError('Allowed heavy ordinals must be sorted, unique and in range')
        counts = np.array([len(v) for v in allowed_ordinals], dtype=np.int64)
    eligible = counts >= 2
    if allowed_ordinals is not None:
        allowed_ordinals = [v for v, keep in zip(allowed_ordinals, eligible) if keep]
    ids, counts = ids[eligible], counts[eligible]
    kept = torch.empty((0, 3), dtype=torch.long)
    for start in range(0, len(ids), chunk_molecules):
        local = torch.from_numpy(counts[start:start + chunk_molecules].copy())
        multiplicity = local if level == 'node' else local * (local - 1)
        rows = _candidate_rows(torch.from_numpy(ids[start:start + chunk_molecules].copy()), multiplicity, level)
        if allowed_ordinals is not None:
            # Score and store ORIGINAL heavy ordinals, including gaps left by excluded elements.
            original = torch.from_numpy(np.concatenate(allowed_ordinals[start:start + chunk_molecules]))
            starts = torch.cumsum(local, dim=0) - local
            offsets = torch.repeat_interleave(starts, multiplicity)
            rows[:, 1] = original[offsets + rows[:, 1]]
            if level == 'edge':
                rows[:, 2] = original[offsets + rows[:, 2]]
        rows = torch.cat((kept, rows))
        if len(rows) > cap:
            scores = _stable_score(rows[:, 0], rows[:, 1], rows[:, 2], seed)
            boundary = torch.topk(scores, cap, largest=False, sorted=False).values.max()
            below = rows[scores < boundary]
            ties = _lexicographic_rows(rows[scores == boundary])
            kept = torch.cat((below, ties[:cap - len(below)]))
        else:
            kept = rows
    return _lexicographic_rows(kept)


def labels_for_rows(source, rows, level):
    labels, unsupported = [], Counter()
    cached_id, heavy = None, None
    for source_id, i, j in rows.tolist():
        if source_id != cached_id:
            molecule = source[int(source_id)]
            heavy = molecule[molecule[:, 0] > 1]
            cached_id = source_id
        zi = int(heavy[i, 0])
        if zi not in SYMBOLS:
            raise ValueError(f'Unknown element Z={zi} at source_id={source_id}')
        if level == 'node':
            # Atomic number, subsequently compacted using training classes only.
            labels.append(zi)
        else:
            zj = int(heavy[j, 0])
            if zj not in SYMBOLS:
                raise ValueError(f'Unknown element Z={zj} at source_id={source_id}')
            a, b = SYMBOLS[zi], SYMBOLS[zj]
            if a not in bond_analyze.bonds1 or b not in bond_analyze.bonds1[a]:
                unsupported['-'.join(sorted((a, b)))] += 1
                labels.append(-1)  # Unknown is not a reliable non-bond label.
            else:
                # Match QM9 labels: float32 clean geometry and all bond orders.
                distance = torch.linalg.vector_norm(torch.as_tensor(heavy[i, 1:].copy()).float()
                                                    - torch.as_tensor(heavy[j, 1:].copy()).float()).item()
                labels.append(bond_analyze.get_bond_order(a, b, distance, check_exists=True))
    values = np.asarray(labels, dtype=np.int64)
    return values, {'counts': dict(sorted(Counter(map(str, values)).items())),
                    'unsupported_pairs': dict(unsupported), 'unsupported_rows': int((values < 0).sum()),
                    'bonded_rows': int((values > 0).sum()) if level == 'edge' else None}


def prepare_manifest(source_file, out, *, cknna_rows=10000, train_rows=200000,
                     eval_rows=20000, seed=0, chunk_molecules=128):
    out = new_directory(out)
    source_file = Path(source_file).resolve()
    source, split_ids = load_geom_source(source_file)
    split_ids['valid'] = split_ids.pop('val')
    identity = geom_data_manifest(SimpleNamespace(geom_data_file=str(source_file)))
    raw = np.load(source_file, mmap_mode='r')
    heavy_counts = np.add.reduceat((raw[:, 1] > 1).astype(np.int64), source.offsets[:-1])
    # This filter changes the sampling population, never the coordinates/model input.
    all_ordinals = []
    for source_id in range(len(source)):
        numbers = source[source_id][:, 0]
        all_ordinals.append(np.flatnonzero(np.isin(numbers[numbers > 1], ALLOWED_ATOMIC_NUMBERS)))
    allowed_counts = np.array([len(v) for v in all_ordinals], dtype=np.int64)
    arrays, summary = {}, {}
    for purpose, split, cap in [('cknna', 'test', cknna_rows), ('probe', 'train', train_rows),
                                ('probe', 'valid', eval_rows), ('probe', 'test', eval_rows)]:
        name = f'{purpose}/{split}'
        ids = np.asarray(split_ids[split], dtype=np.int64)
        counts = heavy_counts[ids]
        filtered_counts = allowed_counts[ids]
        selected_ordinals = [all_ordinals[i] for i in ids]
        summary[name] = {'molecules': len(ids), 'eligible_molecules': int((filtered_counts >= 2).sum()),
                         'original_heavy_eligible_molecules': int((counts >= 2).sum()),
                         'excluded_element_atoms': int((counts - filtered_counts).sum()), 'levels': {}}
        for level in LEVELS:
            rows = select_rows_streaming(ids, counts, level, cap, seed, chunk_molecules,
                                         allowed_ordinals=selected_ordinals).numpy()
            if not len(rows):
                raise ValueError(f'No eligible rows for {name}/{level}')
            labels, stats = labels_for_rows(source, rows, level)
            arrays[f'{name}/{level}/row_ids'] = rows
            arrays[f'{name}/{level}/labels'] = labels
            hc = filtered_counts[filtered_counts >= 2]
            stats.update(selected_rows=len(rows), selected_molecules=len(np.unique(rows[:, 0])),
                         candidate_rows=int(hc.sum() if level == 'node' else (hc * (hc - 1)).sum()))
            summary[name]['levels'][level] = stats
        print(f'[prepare] {name}: {summary[name]}', flush=True)
    # Diagnose before costly model forward; no replacement sampling or class deletion.
    probe_issues = []
    for level in LEVELS:
        values = [arrays[f'probe/{split}/{level}/labels'] for split in SPLITS]
        if level == 'edge':
            values = [v[v > 0] for v in values]
        for split, values_split in zip(SPLITS, values):
            if len(values_split) < (2 if split == 'train' else 1):
                probe_issues.append(f'{level}/{split}: insufficient labeled rows ({len(values_split)})')
            missing = set(values_split.tolist()) - set(values[0].tolist())
            if missing:
                probe_issues.append(f'{level}/{split}: classes absent from train: {sorted(missing)}')
    np.savez(out / 'rows.npz', **arrays)
    meta = {'protocol': PROTOCOL, 'source_file': str(source_file), 'data_identity': identity,
            'split_ids': split_ids, 'sampling': {'strategy': 'row_uniform', 'seed': seed,
            'min_heavy_atoms': 2, 'cknna_rows': cknna_rows, 'train_rows': train_rows, 'eval_rows': eval_rows,
            'allowed_atomic_numbers': list(ALLOWED_ATOMIC_NUMBERS),
            'allowed_elements': [SYMBOLS[z] for z in ALLOWED_ATOMIC_NUMBERS],
            'element_filter': 'before_sampling_node_and_both_edge_endpoints',
            'min_allowed_atoms': 2, 'row_ordinals': 'original_heavy_atom_order',
            'tie_break': 'lexicographic_source_heavy_i_heavy_j'},
            'label_protocol': 'atomic_number; clean_float32_geometry_get_bond_order; unknown=-1; bond_probe>0',
            'chemical_identity_overlap': 'not_assessed; split unit is source conformer block',
            'summary': summary, 'probe_issues': probe_issues,
            'rows_sha256': file_sha256(out / 'rows.npz'), 'analysis_code_sha256': analysis_code_hash()}
    meta['manifest_id'] = json_hash(meta)
    write_json(out / 'manifest.json', meta)
    return meta


def load_manifest(path):
    path = Path(path)
    meta = json.loads((path / 'manifest.json').read_text())
    identity = meta.pop('manifest_id')
    if meta.get('protocol') != PROTOCOL or json_hash(meta) != identity:
        raise ValueError('Manifest protocol/hash mismatch; prepare a new eight-element v2 cohort')
    if (meta['sampling'].get('allowed_atomic_numbers') != list(ALLOWED_ATOMIC_NUMBERS)
            or meta['sampling'].get('element_filter') != 'before_sampling_node_and_both_edge_endpoints'):
        raise ValueError('Manifest must use the fixed eight-element pre-sampling filter')
    meta['manifest_id'] = identity
    if file_sha256(path / 'rows.npz') != meta['rows_sha256']:
        raise ValueError('Sampling rows hash mismatch')
    with np.load(path / 'rows.npz', allow_pickle=False) as archive:
        meta['rows'] = {name: {level: {field: archive[f'{name}/{level}/{field}'].copy()
                        for field in ('row_ids', 'labels')} for level in LEVELS} for name in meta['summary']}
    return meta


def source_from_manifest(manifest, source_file=None):
    path = Path(source_file or manifest['source_file']).resolve()
    identity = geom_data_manifest(SimpleNamespace(geom_data_file=str(path)))
    if identity != manifest['data_identity']:
        raise ValueError('Source/permutation identity differs from frozen manifest')
    return load_geom_source(path)[0]


def load_record(directory):
    directory = Path(directory)
    record = json.loads((directory / 'record.json').read_text())
    for name, digest in record['files'].items():
        if file_sha256(directory / name) != digest:
            raise ValueError(f'Artifact file hash mismatch: {directory / name}')
    return record


def group_rows(rows):
    """Map source IDs to positions in a lexicographically ordered row array."""
    ids, starts, counts = np.unique(rows[:, 0], return_index=True, return_counts=True)
    return {int(i): np.arange(start, start + count) for i, start, count in zip(ids, starts, counts)}


class RowWriter:
    """Disk-backed feature rows; fail on duplicates, incomplete or non-finite data."""
    def __init__(self, directory, sizes):
        self.directory = Path(directory)
        self.sizes = sizes
        self.maps = {}
        self.seen = {}

    def add(self, name, indices, values):
        values = np.asarray(values, dtype=np.float32)
        indices = np.asarray(indices, dtype=np.int64)
        if values.ndim != 2 or len(values) != len(indices) or not np.isfinite(values).all():
            raise ValueError(f'Invalid feature matrix for {name}')
        if name not in self.maps:
            self.maps[name] = np.lib.format.open_memmap(self.directory / f'{name}.npy', mode='w+',
                dtype=np.float32, shape=(self.sizes[name.split('_')[-1]], values.shape[1]))
            self.seen[name] = np.zeros(len(self.maps[name]), dtype=bool)
        if len(np.unique(indices)) != len(indices) or self.seen[name][indices].any():
            raise ValueError(f'Duplicate output row in {name}')
        self.maps[name][indices] = values
        self.seen[name][indices] = True

    def finish(self, expected):
        if set(self.maps) != set(expected) or any(not s.all() for s in self.seen.values()):
            raise ValueError('Incomplete feature coverage')
        for value in self.maps.values():
            value.flush()
        self.maps.clear()
        return {f'{name}.npy': file_sha256(self.directory / f'{name}.npy') for name in expected}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cknna-rows', type=int, default=10000)
    parser.add_argument('--train-rows', type=int, default=200000)
    parser.add_argument('--eval-rows', type=int, default=20000)
    parser.add_argument('--sampling-seed', type=int, default=0)
    parser.add_argument('--chunk-molecules', type=int, default=128)
    args = parser.parse_args(argv)
    result = prepare_manifest(args.source, args.out, cknna_rows=args.cknna_rows,
        train_rows=args.train_rows, eval_rows=args.eval_rows, seed=args.sampling_seed,
        chunk_molecules=args.chunk_molecules)
    if result['probe_issues']:
        print('PROBE PREFLIGHT ISSUES (no resampling performed):', result['probe_issues'])


if __name__ == '__main__':
    main()
