"""Extract source-paired raw Drugs denoising features, one backbone per process."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .data import (LEVELS, RowWriter, analysis_code_hash, file_sha256, group_rows, json_hash,
                   load_manifest, new_directory, source_from_manifest, write_json)
from results_analysis.representation_analysis.extractors.edm_geoldm_common import (
    apply_runtime_overrides, clean_input_tensors, latent_or_observed_xh,
    load_checkpoint_state, load_training_args, make_noisy_state,
)


def freeze_analysis_model(model):
    """Freeze model parameters and enable evaluation mode."""
    model.eval()
    for parameter in model.parameters():
        # Set the flag directly: GeoLDM assigns a bool to requires_grad_.
        parameter.requires_grad = False


def make_batch(source, ids, atomic_numbers):
    """All atoms remain model inputs; raw analysis rows select heavy atoms only."""
    molecules = [np.asarray(source[int(i)]) for i in ids]
    max_atoms = max(len(m) for m in molecules)
    size = len(molecules)
    positions = torch.zeros(size, max_atoms, 3)
    charges = torch.zeros(size, max_atoms, 1)
    one_hot = torch.zeros(size, max_atoms, len(atomic_numbers))
    mask = torch.zeros(size, max_atoms, dtype=torch.bool)
    heavy = torch.zeros_like(mask)
    vocab = {int(z): i for i, z in enumerate(atomic_numbers)}
    for b, molecule in enumerate(molecules):
        z = molecule[:, 0].astype(np.int64)
        if not np.isfinite(molecule).all() or not np.array_equal(z, molecule[:, 0]):
            raise ValueError('Invalid source geometry or atomic numbers')
        if set(z) - set(vocab):
            raise ValueError(f'Source {ids[b]} contains atoms outside checkpoint vocabulary')
        n = len(z)
        positions[b, :n] = torch.tensor(molecule[:, 1:].copy(), dtype=torch.float32)
        charges[b, :n, 0] = torch.tensor(z)
        one_hot[b, torch.arange(n), torch.tensor([vocab[int(v)] for v in z])] = 1
        mask[b, :n] = True
        heavy[b, :n] = torch.tensor(z > 1)
    offdiag = ~torch.eye(max_atoms, dtype=torch.bool).unsqueeze(0)
    edge = (mask[:, :, None] & mask[:, None, :] & offdiag).reshape(-1, 1)
    heavy_edge = heavy[:, :, None] & heavy[:, None, :] & offdiag
    return {'positions': positions, 'charges': charges, 'one_hot': one_hot, 'atom_mask': mask,
            'edge_mask': edge, 'heavy_atom_mask': heavy, 'heavy_atom_edge_mask': heavy_edge,
            'dataset_index': torch.tensor(ids, dtype=torch.long)}


def batch_selection(ids, heavy_counts, rows, groups, level):
    """Map selected heavy ordinals into the model's flattened raw outputs."""
    output_indices, raw_indices = [], []
    offset = 0
    for source_id, h in zip(ids, heavy_counts):
        h = int(h)
        selected = groups.get(int(source_id))
        if selected is not None:
            local = rows[selected]
            ordinal = local[:, 1] if level == 'node' else local[:, 1] * (h - 1) + local[:, 2] - (local[:, 2] > local[:, 1])
            output_indices.extend(selected.tolist())
            raw_indices.extend((offset + ordinal).tolist())
        offset += h if level == 'node' else h * (h - 1)
    return np.asarray(output_indices, dtype=np.int64), np.asarray(raw_indices, dtype=np.int64), offset


def package_code_hash(package):
    files = []
    for sub in ('egnn', 'equivariant_diffusion', 'qm9', 'configs'):
        files.extend((package / sub).rglob('*.py'))
    return json_hash({str(p.relative_to(package)): file_sha256(p) for p in sorted(files)})


def extract(args):
    manifest = load_manifest(args.manifest)
    if args.purpose == 'probe' and manifest['probe_issues']:
        raise ValueError(f"Resolve probe label preflight before forward: {manifest['probe_issues']}")
    name = f'{args.purpose}/{args.split}'
    if name not in manifest['rows']:
        raise ValueError('CKNNA uses test only; probes use train/valid/test')
    if not 0 <= args.timestep <= 1 or args.batch_size < 1:
        raise ValueError('Require timestep in [0,1] and a positive batch size')
    if args.smoke_batches is not None and args.smoke_batches < 1:
        raise ValueError('smoke-batches must be positive')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; refusing silent CPU fallback')
    source = source_from_manifest(manifest, args.source)
    rows = {level: manifest['rows'][name][level]['row_ids'] for level in LEVELS}
    groups = {level: group_rows(rows[level]) for level in LEVELS}
    ids = sorted(set().union(*(set(g) for g in groups.values())))
    package = args.package_root.resolve()
    checkpoint, args_pickle, out = args.checkpoint.resolve(), args.args_pickle.resolve(), args.out.resolve()
    train_args = load_training_args(args_pickle)
    if getattr(train_args, 'dataset', None) != 'geom' or getattr(train_args, 'remove_h', False):
        raise ValueError('This protocol requires an all-atom GEOM checkpoint')
    if getattr(train_args, 'conditioning', []) or getattr(train_args, 'filter_molecule_size', None) is not None:
        raise ValueError('Require unconditional checkpoint with the unfiltered shared split')
    for field in ('val_proportion', 'test_proportion'):
        if float(getattr(train_args, field, .1)) != .1:
            raise ValueError(f'Checkpoint {field} differs from shared 10% split')
    saved_identity = getattr(train_args, 'geom_data_manifest', None)
    if saved_identity is not None and saved_identity != manifest['data_identity']:
        raise ValueError('Checkpoint training-data identity differs from analysis source')
    expected_repa = args.variant == 'mrepa'
    if ('repa' in train_args.model) != expected_repa:
        raise ValueError('variant label disagrees with checkpoint model')
    if train_args.n_layers != 4:
        raise ValueError('This Drugs protocol expects exactly four denoising layers')
    overrides = SimpleNamespace(data_dir=None, dataset=None, batch_size=args.batch_size,
                                num_workers=0, device=args.device)
    train_args = apply_runtime_overrides(train_args, overrides, force_repa_dataset=False)
    train_args.local_rank = 0
    if args.backbone == 'geoldm' and getattr(train_args, 'ae_path', None) is not None:
        raise ValueError('External AE checkpoint needs an explicit provenance adapter; expected embedded trainable AE')
    out = new_directory(out)
    # Package-local imports must not be mixed across backbone processes.
    if any(key in sys.modules for key in ('egnn', 'qm9.models', 'configs.datasets_config')):
        raise RuntimeError('Run each backbone extraction in a fresh Python process')
    sys.path.insert(0, str(package))
    os.chdir(package)
    from configs.datasets_config import get_dataset_info
    from qm9 import models
    dataset_info = get_dataset_info('geom', False)
    device = torch.device(args.device)
    torch.manual_seed(0)
    if args.backbone == 'geoldm':
        if not getattr(train_args, 'train_diffusion', False):
            raise ValueError('Expected a GeoLDM latent diffusion checkpoint')
        # Disable dynamic UniMol initialization; analysis calls raw dynamics only.
        model, _, _ = models.get_latent_diffusion(train_args, device, dataset_info, None,
                                                  has_precomputed_reprs=True)
    else:
        model, _, _ = models.get_model(train_args, device, dataset_info, None)
    model = model.to(device).eval()
    checkpoint_info = load_checkpoint_state(model, checkpoint, device, strict=True)
    freeze_analysis_model(model)
    writer = RowWriter(out, {level: len(rows[level]) for level in LEVELS})
    with torch.inference_mode():
        for batch_index, start in enumerate(range(0, len(ids), args.batch_size)):
            if args.smoke_batches is not None and batch_index >= args.smoke_batches:
                break
            batch_ids = ids[start:start + args.batch_size]
            data = make_batch(source, batch_ids, dataset_info['atomic_nb'])
            heavy = data['heavy_atom_mask']
            heavy_edge = data['heavy_atom_edge_mask']
            if batch_index == 0:
                print('[batch shapes]', {k: tuple(v.shape) for k, v in data.items()}, flush=True)
            x, h, node_mask, edge_mask = clean_input_tensors(train_args, data, device, torch.float32)
            clean_x, clean_h = latent_or_observed_xh(model, x, h, node_mask, edge_mask, None)
            t, z = make_noisy_state(model, clean_x, clean_h, node_mask, args.timestep, args.noise_seed, batch_index)
            outputs = model.dynamics._forward(t, z, node_mask, edge_mask, None,
                pretrain_node_mask=heavy.to(device), pretrain_pair_mask=heavy_edge.to(device), return_analysis=True)
            if not isinstance(outputs, tuple) or not isinstance(outputs[-1], dict):
                raise ValueError('Model did not return raw analysis states')
            states = outputs[-1]
            if set(states) != {1, 2, 3, 4}:
                raise ValueError(f'Expected L1-L4, got {sorted(states)}')
            for level in LEVELS:
                selected, raw, total = batch_selection(batch_ids, heavy.sum(dim=1).tolist(), rows[level], groups[level], level)
                for layer, state in states.items():
                    features = state[f'{level}_raw']
                    if features.ndim != 2 or len(features) != total:
                        raise ValueError(f'{level} raw/mask row count mismatch')
                    if len(selected):
                        values = features[torch.as_tensor(raw, device=device)].cpu().numpy()
                        writer.add(f'L{layer}_{level}', selected, values)
            if batch_index % 50 == 0:
                print(f'[extract] {args.backbone}/{args.variant}/{name} noise={args.noise_seed} {start}/{len(ids)}', flush=True)
    expected = [f'L{layer}_{level}' for layer in range(1, 5) for level in LEVELS]
    repa_types = getattr(train_args, 'repa_align_types', None)
    if repa_types is None and expected_repa and args.backbone == 'geoldm':
        repa_types = ['node', 'edge'] + (['cls'] if train_args.cls_z_dim > 0 else [])
    record = {'artifact': 'geom_drugs_raw_features', 'manifest_id': manifest['manifest_id'],
        'data_identity': manifest['data_identity'], 'purpose': args.purpose, 'split': args.split,
        'backbone': args.backbone, 'variant': args.variant, 'checkpoint': str(checkpoint), **checkpoint_info,
        'args_pickle': str(args_pickle), 'args_sha256': file_sha256(args_pickle),
        'training_data_binding': 'verified_saved_fingerprint' if saved_identity else 'legacy_checkpoint_unverified',
        'training_alignment_types': repa_types if expected_repa else [],
        'timestep': args.timestep, 'noise_seed': args.noise_seed, 'data_seed': 0,
        'batch_size': args.batch_size, 'molecule_order_sha256': json_hash(ids),
        'layers': [1, 2, 3, 4], 'representation': 'raw_denoising_heavy_node_ordered_offdiag_edge',
        'analysis_code_sha256': analysis_code_hash(), 'package_code_sha256': package_code_hash(package)}
    if args.smoke_batches is not None:
        record.update(artifact='geom_drugs_smoke_only', requested_batches=args.smoke_batches,
                      observed_rows={name: int(seen.sum()) for name, seen in writer.seen.items()})
        for value in writer.maps.values():
            value.flush()
        write_json(out / 'smoke.json', record)
        print(f'Smoke complete: {out / "smoke.json"}; not a complete feature artifact')
        return
    record['files'] = writer.finish(expected)
    write_json(out / 'record.json', record)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--backbone', choices=['edm', 'geoldm'], required=True)
    parser.add_argument('--variant', choices=['baseline', 'mrepa'], required=True)
    parser.add_argument('--package-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--args-pickle', type=Path, required=True)
    parser.add_argument('--purpose', choices=['cknna', 'probe'], required=True)
    parser.add_argument('--split', choices=['train', 'valid', 'test'], required=True)
    parser.add_argument('--noise-seed', type=int, required=True)
    parser.add_argument('--timestep', type=float, default=.1)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke-batches', type=int, help='Debug only: write smoke.json, never a complete record.json')
    extract(parser.parse_args(argv))


if __name__ == '__main__':
    main()
