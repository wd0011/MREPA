"""Run QM9 or GEOM-Drugs representation analysis from one JSON configuration."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MODULE = 'results_analysis.representation_analysis'
PACKAGES = {'edm': 'e3_diffusion_for_molecules', 'geoldm': 'GeoLDM'}
STAGES = {
    'qm9': {'check', 'all', 'alignment', 'probe'},
    'geom_drugs': {'check', 'all', 'prepare', 'targets', 'smoke', 'extract', 'metrics'},
}


def resolve_path(base, value):
    path = Path(value).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def command(module, **options):
    result = [sys.executable, '-m', f'{MODULE}.{module}']
    for key, value in options.items():
        flag = '--' + key.replace('_', '-')
        if isinstance(value, bool):
            if value:
                result.append(flag)
        elif value is not None:
            result.append(flag)
            result.extend(str(item) for item in (value if isinstance(value, list) else [value]))
    return result


def build_commands(config, base, stage):
    task = config['task']
    if task not in STAGES or stage not in STAGES[task]:
        raise ValueError(f'Unsupported task/stage: {task}/{stage}')
    gpu = config['gpu_id']
    if type(gpu) is not int or gpu < 0:
        raise ValueError('gpu_id must be a non-negative integer')
    models = config['models']
    if not models:
        raise ValueError('models must contain at least one model')
    identities = set()
    for model in models:
        if model['backbone'] not in PACKAGES:
            raise ValueError(f"Unknown backbone: {model['backbone']}")
        name = model['name']
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name):
            raise ValueError('Model name must contain only letters, digits, _, . or -')
        identity = name if task == 'qm9' else (model['backbone'], model['variant'])
        if identity in identities:
            raise ValueError(f'Duplicate model identity: {identity}')
        identities.add(identity)
        if not isinstance(model['conditioning'], list):
            raise ValueError('conditioning must be a list of property names')
        if task == 'geom_drugs' and (model['conditioning'] or model['variant'] not in {'baseline', 'mrepa'}):
            raise ValueError('Drugs requires unconditional baseline or mrepa models')
    output = resolve_path(base, config['output_dir'])

    def model_options(model):
        return dict(backbone=model['backbone'], variant=model['variant'],
                    package_root=ROOT / 'pkgs' / PACKAGES[model['backbone']],
                    checkpoint=resolve_path(base, model['checkpoint']),
                    args_pickle=resolve_path(base, model['args_pickle']))

    if task == 'qm9':
        options = config['qm9']
        data = resolve_path(base, config['data']['qm9_dir'])
        validations, jobs = [], []
        for model in models:
            conditional = bool(model['conditioning'])
            validations.append(command(
                'runners.validate_analysis_model',
                expected_conditioning=' '.join(model['conditioning']),
                expected_dataset_cohort='second_half' if conditional else 'full',
                expected_variant=model['variant'],
                args_pickle=resolve_path(base, model['args_pickle']),
                legacy_none_align_types_as_full=model['backbone'] == 'geoldm' and model['variant'] != 'baseline',
                legacy_missing_align_types_as_node_edge=model.get('legacy_missing_align_types_as_node_edge', False),
            ))
            if stage == 'check':
                continue
            phases = options['phases'] if stage == 'all' else [stage]
            jobs.append(command(
                'runners.run_storage_bounded_analysis', **model_options(model),
                experiment_id=model['name'], data_dir=data,
                dataset='qm9_repa_second_half' if conditional else 'qm9_repa',
                manifest_root=output / 'sampling_manifests',
                temp_root=output / 'features', result_root=output / 'results',
                device='cuda:0', worker_gpu_ids=[gpu],
                analysis_workers=1, probe_workers=1,
                analysis_workers_per_gpu=1, probe_workers_per_gpu=1,
                min_available_memory_gb=options['min_available_memory_gb'],
                batch_size=options['batch_size'], num_workers=options['num_workers'],
                phases=phases, timesteps=options['timesteps'],
                alignment_metrics=options['alignment_metrics'],
                alignment_views=options['alignment_views'],
                keep_features=options['keep_features'],
            ))
        return validations + jobs

    source = resolve_path(base, config['data']['geom_source'])
    options = config['geom_drugs']
    module = 'geom_drugs'
    manifest = output / 'cohort'
    commands = []
    if stage in {'prepare', 'all'}:
        commands.append(command(f'{module}.data', source=source, out=manifest))
    if stage in {'targets', 'all'}:
        commands.append(command(f'{module}.targets', manifest=manifest, source=source,
                                out=output / 'targets', batch_size=options['teacher_batch_size'], device='cuda:0'))
    if stage in {'extract', 'smoke', 'all'}:
        for model in models:
            identity = f"{model['backbone']}/{model['variant']}"
            seeds = [0] if stage == 'smoke' else [0, 1, 2]
            splits = [('cknna', 'test')] if stage == 'smoke' else [
                ('cknna', 'test'), ('probe', 'train'), ('probe', 'valid'), ('probe', 'test')]
            for seed in seeds:
                for purpose, split in splits:
                    destination = (output / 'smoke' / identity if stage == 'smoke' else
                                   output / 'features' / identity / f'noise_{seed}' / purpose / split)
                    commands.append(command(
                        f'{module}.extract', **model_options(model), manifest=manifest, source=source,
                        purpose=purpose, split=split, noise_seed=seed, timestep=0.1,
                        batch_size=options['batch_size'], device='cuda:0', out=destination,
                        smoke_batches=2 if stage == 'smoke' else None,
                    ))
    if stage in {'metrics', 'all'}:
        commands.append(command(
            f'{module}.metrics', manifest=manifest, targets=output / 'targets',
            features_root=output / 'features',
            models=[f"{m['backbone']}/{m['variant']}" for m in models],
            out=output / 'metrics', device='cuda:0',
        ))
    return commands


def check_inputs(config, base, stage):
    task = config['task']
    if task == 'qm9':
        cache = resolve_path(base, config['data']['qm9_dir']) / 'qm9_repa'
        paths = [cache / f'{split}.npz' for split in ('train', 'valid', 'test')]
    else:
        source = resolve_path(base, config['data']['geom_source'])
        paths = [source, source.with_name('geom_permutation.npy')]
    if task == 'qm9' or stage in {'check', 'all', 'smoke', 'extract'}:
        paths.extend(resolve_path(base, model[field]) for model in config['models']
                     for field in ('checkpoint', 'args_pickle'))
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError('Missing inputs:\n' + '\n'.join(missing))


def execution_environment(config):
    environment = os.environ.copy()
    environment['CUDA_VISIBLE_DEVICES'] = str(config['gpu_id'])
    return environment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--stage', default='all', choices=sorted(set.union(*STAGES.values())))
    parser.add_argument('--dry-run', action='store_true', help='Print commands without reading data or running analysis')
    args = parser.parse_args(argv)
    try:
        config_path = args.config.resolve()
        config = json.loads(config_path.read_text())
        commands = build_commands(config, config_path.parent, args.stage)
        if not args.dry_run:
            check_inputs(config, config_path.parent, args.stage)
        for cmd in commands:
            print(f"CUDA_VISIBLE_DEVICES={config['gpu_id']} " + shlex.join(cmd), flush=True)
            if not args.dry_run:
                subprocess.run(cmd, cwd=ROOT, env=execution_environment(config), check=True)
        if not args.dry_run and args.stage == 'check':
            print('Input checks completed. Weight loading is checked during extraction.')
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'ERROR: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
