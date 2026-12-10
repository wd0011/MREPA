"""Shared Base/MREPA GEOM training with process-local data and DDP."""
import copy
import pickle
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import build_geom_dataset as geom
from configs.datasets_config import geom_n_1_with_h
from geom_data import bind_geom_data, load_geom_source, resolve_geom_data_file
from geom_distributed import (cleanup, initialize, is_main, loader_options,
                              make_sampler, run_rank_zero, wrap_training_model)


def build_dataloaders(args, dataset_info):
    if args.sequential and getattr(args, 'ddp', False):
        raise ValueError('DDP requires non-sequential batching to keep rank step counts equal.')
    bind_geom_data(args)
    source, splits = load_geom_source(resolve_geom_data_file(args), args.val_proportion,
                                      args.test_proportion, args.filter_molecule_size)
    raw_transform = geom.GeomDrugsTransform(dataset_info, args.include_charges, 'cpu', args.sequential)
    use_repa = args.model == 'egnn_repa_dynamics'
    loaders = {}
    for split, indices in splits.items():
        teacher = use_repa and split == 'train'
        if teacher:
            data = geom.GeomDrugsProcessedDataset(
                args.repa_geom_root, split, indices, source_molecules=source,
                transform=geom.GeomDrugsTransformForREPA(dataset_info, args.include_charges, 'cpu', args.sequential))
        else:
            data = geom.GeomDrugsSourceDataset(source, indices, raw_transform)
        sampler = (make_sampler(data, split, args.rank, args.world_size, args.seed)
                   if getattr(args, 'ddp', False) else None)
        collate = geom.repa_collate_fn if teacher else geom.data_collate_fn
        worker_args = copy.copy(args)
        if split != 'train':
            worker_args.num_workers = getattr(args, 'eval_num_workers', 0)
            worker_args.persistent_workers = False
        if args.sequential:
            batch_sampler = geom.CustomBatchSampler(torch.utils.data.SequentialSampler(data),
                                                    args.batch_size, False, data.split_indices)
            loaders[split] = DataLoader(data, batch_sampler=batch_sampler, collate_fn=collate,
                                        **loader_options(worker_args))
        else:
            loaders[split] = DataLoader(data, batch_size=args.batch_size, sampler=sampler,
                                        shuffle=(split == 'train' and sampler is None),
                                        collate_fn=collate, **loader_options(worker_args))
    args.train_sampler_padding = (len(loaders['train'].sampler) * args.world_size - len(splits['train'])
                                 if getattr(args, 'ddp', False) else 0)
    return loaders


def restore_checkpoint_args(args):
    if args.resume is None:
        return args
    suffix = '' if args.resume_epoch is None else f'_{args.resume_epoch}'
    with (Path(args.resume) / f'args{suffix}.pickle').open('rb') as handle:
        restored = pickle.load(handle)
    completed = getattr(restored, 'checkpoint_epoch', getattr(restored, 'current_epoch', None))
    if args.resume_epoch is not None:
        completed = args.resume_epoch
    if completed is None:
        raise ValueError('Resume checkpoint has no recorded epoch; specify --resume_epoch.')
    runtime_fields = ('resume', 'resume_epoch', 'ddp', 'ddp_backend', 'ddp_timeout', 'dp',
                      'no_cuda', 'no_wandb', 'online', 'num_workers', 'eval_num_workers', 'prefetch_factor',
                      'persistent_workers', 'pin_memory', 'batch_size', 'n_epochs',
                      'break_train_epoch', 'max_train_batches')
    for key in runtime_fields:
        setattr(restored, key, getattr(args, key))
    # Allow relocation while bind_geom_data still enforces the recorded file hashes.
    restored.geom_data_file = resolve_geom_data_file(args)
    if hasattr(args, 'repa_geom_root'):
        restored.repa_geom_root = args.repa_geom_root
    for key, default in (('seed', 42), ('val_proportion', .1), ('test_proportion', .1)):
        if not hasattr(restored, key):
            setattr(restored, key, default)
    restored.start_epoch = int(completed) + 1
    restored.exp_name += '_resume'
    return restored


def run(args):
    args = restore_checkpoint_args(args)
    if args.remove_h or args.conditioning:
        raise ValueError('This GEOM runner supports unconditional generation with hydrogens.')
    if args.batch_size < 1 or args.test_epochs < 1:
        raise ValueError('batch_size and test_epochs must be positive.')
    if args.max_train_batches is not None and args.max_train_batches < 1:
        raise ValueError('max_train_batches must be positive when set.')
    device = initialize(args)
    try:
        _run(args, device)
    finally:
        cleanup()


def _run(args, device):
    import wandb
    import train_test
    import utils
    from equivariant_diffusion.utils import EMA
    from qm9.models import get_model, get_optim
    from main_geom_drugs_repa import validate_repa_batch

    args.device = device
    args.context_node_nf = 0
    args.datadir = getattr(args, 'datadir', 'qm9/temp')
    dataset_info = copy.deepcopy(geom_n_1_with_h)
    loaders = build_dataloaders(args, dataset_info)
    if not len(loaders['train']):
        raise ValueError('Training split is empty.')
    if args.model == 'egnn_repa_dynamics':
        # Validate one local batch without starting and discarding a worker iterator.
        index = next(iter(loaders['train'].sampler))
        validate_repa_batch(geom.repa_collate_fn([loaders['train'].dataset[index]]), args)

    def start_logging():
        utils.create_folders(args)
        args.wandb_usr = utils.get_wandb_username(args.wandb_usr)
        mode = 'disabled' if args.no_wandb else ('online' if args.online else 'offline')
        wandb.init(entity=args.wandb_usr, name=args.exp_name, project='e3_diffusion_geom',
                   config=vars(args), settings=wandb.Settings(_disable_stats=True), reinit=True, mode=mode)
        print(f'world_size={args.world_size}; per-rank batch={args.batch_size}; '
              f'global batch={args.global_batch_size}; workers/rank={args.num_workers}; '
              f'prefetch/worker={args.prefetch_factor}; train padding={args.train_sampler_padding}')

    run_rank_zero(args, start_logging)
    model, nodes_dist, prop_dist = get_model(args, device, dataset_info, loaders['train'])
    model = model.to(device)
    optim = get_optim(args, model)
    suffix = '' if args.resume_epoch is None else f'_{args.resume_epoch}'
    if args.resume is not None:
        model.load_state_dict(torch.load(Path(args.resume) / f'generative_model{suffix}.npy', map_location=device))
        optim.load_state_dict(torch.load(Path(args.resume) / f'optim{suffix}.npy', map_location=device))
    model_parallel = wrap_training_model(model, args, device)
    # DDP constructor synchronizes model state before each rank makes its EMA copy.
    model_ema = copy.deepcopy(model) if args.ema_decay > 0 else model
    ema = EMA(args.ema_decay) if args.ema_decay > 0 else None
    if args.resume is not None and ema is not None:
        model_ema.load_state_dict(torch.load(Path(args.resume) / f'generative_model_ema{suffix}.npy',
                                             map_location=device))
    queue = utils.Queue()
    queue.add(3000)
    best_val = getattr(args, 'best_nll_val', float('inf'))
    best_test = getattr(args, 'best_nll_test', float('inf'))
    for epoch in range(args.start_epoch, args.n_epochs):
        sampler = loaders['train'].sampler
        if hasattr(sampler, 'set_epoch'):
            sampler.set_epoch(epoch)
        started = time.time()
        train_test.train_epoch(args, loaders['train'], epoch, model, model_parallel,
                               model_ema, ema, device, torch.float32, None, optim,
                               nodes_dist, queue, dataset_info, prop_dist)
        elapsed = time.time() - started
        if is_main(args):
            print(f'Epoch {epoch} took {elapsed:.1f} seconds.')
            wandb.log({'Train epoch seconds': elapsed}, commit=False)
        if epoch % args.test_epochs != 0:
            continue
        def analyze():
            if hasattr(model, 'log_info'):
                wandb.log(model.log_info(), commit=True)
            if not args.break_train_epoch and args.max_train_batches is None:
                train_test.analyze_and_save(epoch, model_ema, nodes_dist, args, device,
                                            dataset_info, prop_dist, n_samples=args.n_stability_samples)
        run_rank_zero(args, analyze)
        # Unwrapped EMA avoids DDP forward collectives on uneven/nonpadded eval shards.
        val = train_test.test(args, loaders['val'], epoch, model_ema, device, torch.float32,
                              None, nodes_dist, partition='Val')
        test = train_test.test(args, loaders['test'], epoch, model_ema, device, torch.float32,
                               None, nodes_dist, partition='Test')
        improved = val < best_val
        if improved:
            best_val, best_test = val, test
        args.current_epoch = args.checkpoint_epoch = epoch
        args.best_nll_val, args.best_nll_test = best_val, best_test
        def save():
            if args.save_model:
                directory = Path('outputs') / args.exp_name
                for tag in ([f'_{epoch}', ''] if improved else [f'_{epoch}']):
                    utils.save_model(model, str(directory / f'generative_model{tag}.npy'))
                    utils.save_model(optim, str(directory / f'optim{tag}.npy'))
                    if ema is not None:
                        utils.save_model(model_ema, str(directory / f'generative_model_ema{tag}.npy'))
                    with (directory / f'args{tag}.pickle').open('wb') as handle:
                        pickle.dump(args, handle)
            print(f'Val NLL {val:.4f}; Test NLL {test:.4f}; best Val NLL {best_val:.4f}')
            wandb.log({'Val loss': val, 'Test loss': test,
                       'Best cross-validated test loss': best_test}, commit=True)
        run_rank_zero(args, save)
    run_rank_zero(args, wandb.finish)
