# Rdkit import should be first, do not move it
try:
    from rdkit import Chem
except ModuleNotFoundError:
    pass
import build_geom_dataset
from configs.datasets_config import geom_with_h, geom_n_1_with_h
import copy
from functools import partial
from datetime import timedelta
import utils
import argparse
import wandb
from os.path import join
from qm9.models import get_optim, get_model, get_autoencoder, get_latent_diffusion
from equivariant_diffusion import en_diffusion, en_diffusion_repa
from equivariant_diffusion import utils as diffusion_utils
import torch
import numpy as np
import time
import pickle
from resume_utils import merge_resume_args, resolve_resume_args_path, resolve_resume_checkpoint_path

from qm9.utils import prepare_context, compute_mean_mad
import train_test

parser = argparse.ArgumentParser(description='e3_diffusion')
parser.add_argument('--exp_name', type=str, default='debug_10')

# Latent Diffusion args
parser.add_argument('--train_diffusion', action='store_true',
                    help='Train second stage LatentDiffusionModel model')
parser.add_argument('--ae_path', type=str, default=None,
                    help='Specify first stage model path')
parser.add_argument('--trainable_ae', action='store_true',
                    help='Train first stage AutoEncoder model')

# VAE args
parser.add_argument('--latent_nf', type=int, default=4,
                    help='number of latent features')
parser.add_argument('--kl_weight', type=float, default=0.01,
                    help='weight of KL term in ELBO')

parser.add_argument('--model', type=str, default='egnn_dynamics',
                    help='our_dynamics | schnet | simple_dynamics | '
                         'kernel_dynamics | egnn_dynamics | gnn_dynamics | '
                         'egnn_repa_dynamics | gnn_repa_dynamics')
parser.add_argument('--probabilistic_model', type=str, default='diffusion',
                    help='diffusion')

# Training complexity is O(1) (unaffected), but sampling complexity O(steps).
parser.add_argument('--diffusion_steps', type=int, default=500)
parser.add_argument('--diffusion_noise_schedule', type=str, default='polynomial_2',
                    help='learned, cosine')
parser.add_argument('--diffusion_loss_type', type=str, default='l2',
                    help='vlb, l2')
parser.add_argument('--diffusion_noise_precision', type=float, default=1e-5)

parser.add_argument('--n_epochs', type=int, default=10000)
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--lr', type=float, default=5e-5)
parser.add_argument('--break_train_epoch', type=eval, default=False,
                    help='True | False')
parser.add_argument('--ddp', type=eval, default=False,
                    help='True | False')
parser.add_argument('--local_rank', type=int, default=-1,
                    help='Local rank for distributed training')
parser.add_argument('--condition_time', type=eval, default=True,
                    help='True | False')
parser.add_argument('--clip_grad', type=eval, default=True,
                    help='True | False')
parser.add_argument('--trace', type=str, default='hutch',
                    help='hutch | exact')
# EGNN args -->
parser.add_argument('--n_layers', type=int, default=6,
                    help='number of layers')
parser.add_argument('--inv_sublayers', type=int, default=1,
                    help='number of layers')
parser.add_argument('--nf', type=int, default=192,
                    help='number of layers')
parser.add_argument('--tanh', type=eval, default=True,
                    help='use tanh in the coord_mlp')
parser.add_argument('--attention', type=eval, default=True,
                    help='use attention in the EGNN')
parser.add_argument('--norm_constant', type=float, default=1,
                    help='diff/(|diff| + norm_constant)')
parser.add_argument('--sin_embedding', type=eval, default=False,
                    help='whether using or not the sin embedding')
# <-- EGNN args
parser.add_argument('--ode_regularization', type=float, default=1e-3)
parser.add_argument('--dataset', type=str, default='geom',
                    help='dataset name')
parser.add_argument('--filter_n_atoms', type=int, default=None,
                    help='When set to an integer value, QM9 will only contain molecules of that amount of atoms')
parser.add_argument('--dequantization', type=str, default='argmax_variational',
                    help='uniform | variational | argmax_variational | deterministic')
parser.add_argument('--n_report_steps', type=int, default=50)
parser.add_argument('--wandb_usr', type=str)
parser.add_argument('--no_wandb', action='store_true', help='Disable wandb')
parser.add_argument('--online', type=bool, default=True, help='True = wandb online -- False = wandb offline')
parser.add_argument('--no-cuda', action='store_true', default=False, help='disable CUDA training')
parser.add_argument('--save_model', type=eval, default=True, help='save model')
parser.add_argument('--generate_epochs', type=int, default=4)
parser.add_argument('--num_workers', type=int, default=0,
                    help='Number of worker for the dataloader')
parser.add_argument('--test_epochs', type=int, default=20)
parser.add_argument('--data_augmentation', type=eval, default=False,
                    help='use attention in the EGNN')
parser.add_argument("--conditioning", nargs='+', default=[],
                    help='multiple arguments can be passed, '
                         'including: homo | onehot | lumo | num_atoms | etc. '
                         'usage: "--conditioning H_thermo homo onehot H_thermo"')

parser.add_argument('--resume', type=str, default=None,
                    help='')
parser.add_argument('--start_epoch', type=int, default=0,
                    help='')
parser.add_argument('--ema_decay', type=float, default=0,
                    help='Amount of EMA decay, 0 means off. A reasonable value'
                         ' is 0.999.')
parser.add_argument('--augment_noise', type=float, default=0)
parser.add_argument('--n_stability_samples', type=int, default=20,
                    help='Number of samples to compute the stability')
parser.add_argument('--normalize_factors', type=eval, default=[1, 4, 10],
                    help='normalize factors for [x, categorical, integer]')
parser.add_argument('--remove_h', action='store_true')
parser.add_argument('--include_charges', type=eval, default=False, help='include atom charge or not')
parser.add_argument('--visualize_every_batch', type=int, default=5000)
parser.add_argument('--normalization_factor', type=float,
                    default=100, help="Normalize the sum aggregation of EGNN")
parser.add_argument('--aggregation_method', type=str, default='sum',
                    help='"sum" or "mean" aggregation for the graph network')
parser.add_argument('--filter_molecule_size', type=int, default=None,
                    help="Only use molecules below this size.")
parser.add_argument('--sequential', action='store_true',
                    help='Organize data by size to reduce average memory usage.')

# <-- MREPA args
parser.add_argument('--alignment_layer', type=int, default=-1,
                    help='-1 for weighted alignment; [1, n_layers] indicating perform alignment on specified layer')
parser.add_argument('--projector_dim', type=int, default=512,
                    help='hidden dim of alignment projector')
parser.add_argument('--node_z_dim', type=int, default=1536,
                    help='node feature dim of pretrained molecule model')
parser.add_argument('--edge_z_dim', type=int, default=512,
                    help='edge feature dim of pretrained molecule model')
parser.add_argument('--cls_z_dim', type=int, default=0,
                    help='cls feature dim of pretrained molecule model, 0 means use no cls alignment.')
parser.add_argument('--align_factor', type=float, default=0.5,
                    help='Representation align factor')
args = parser.parse_args()

if args.remove_h:
    raise NotImplementedError()
else:
    dataset_info = geom_n_1_with_h

args.cuda = not args.no_cuda and torch.cuda.is_available()

# Initialize DDP if enabled
if args.ddp:
    torch.distributed.init_process_group(backend='nccl',
                                         timeout=timedelta(seconds=3600))  # set timeout for result analyzing.
    args.local_rank = torch.distributed.get_rank()
    torch.cuda.set_device(args.local_rank)
    device = torch.device(f"cuda:{args.local_rank}")
    args.world_size = torch.distributed.get_world_size()
else:
    device = torch.device("cuda" if args.cuda else "cpu")
    args.local_rank = 0
    args.world_size = 1

# Optimization: Enable cudnn benchmark for faster training with fixed input sizes
if args.cuda:
    torch.backends.cudnn.benchmark = True

dtype = torch.float32

use_repa = True if 'repa' in args.model else False
dataloaders = {}
if use_repa:
    # pretrain_model = build_geom_dataset.init_unimolv2_predictor(batch_size=args.batch_size, device=device, use_ddp=args.ddp)
    # collate_fn = partial(build_geom_dataset.repa_collate_fn)
    data_file = './data/geom/geom_drugs_1.npy'
    root_dir = './data/geom'
    collate_fn = build_geom_dataset.repa_collate_fn
    transform = build_geom_dataset.GeomDrugsTransformForREPA(dataset_info, args.include_charges, device,
                                                             args.sequential)
    split_indices = build_geom_dataset.load_split_data(data_file, val_proportion=0.1, test_proportion=0.1,
                                                       filter_size=args.filter_molecule_size, return_indices=True)
    # split_indices = {sk: si[:100] for sk, si in split_indices.items()} ## for debug
    for split in ['train', 'val', 'test']:
        dataset = build_geom_dataset.GeomDrugsProcessedDataset(root_dir, split, split_indices[split], transform)
        shuffle = (split == 'train') and not args.sequential
        dataloaders[split] = build_geom_dataset.GeomDrugsDataLoader(
            sequential=args.sequential, dataset=dataset, batch_size=args.batch_size,
            shuffle=shuffle, collate_fn=collate_fn, num_workers=args.num_workers, use_ddp=args.ddp)
else:
    data_file = './data/geom/geom_drugs_1.npy'
    split_data = build_geom_dataset.load_split_data(data_file, val_proportion=0.1, test_proportion=0.1,
                                                    filter_size=args.filter_molecule_size)

    collate_fn = build_geom_dataset.data_collate_fn
    transform = build_geom_dataset.GeomDrugsTransform(dataset_info, args.include_charges, device, args.sequential)
    for key, data_list in zip(['train', 'val', 'test'], split_data):
        dataset = build_geom_dataset.GeomDrugsDataset(data_list, transform=transform)
        shuffle = (key == 'train') and not args.sequential

        # Sequential dataloading disabled for now.
        dataloaders[key] = build_geom_dataset.GeomDrugsDataLoader(
            sequential=args.sequential, dataset=dataset, batch_size=args.batch_size,
            shuffle=shuffle, collate_fn=collate_fn, num_workers=args.num_workers, use_ddp=args.ddp)
    del split_data
    del data_list

atom_encoder = dataset_info['atom_encoder']
atom_decoder = dataset_info['atom_decoder']

# args, unparsed_args = parser.parse_known_args()
args.wandb_usr = utils.get_wandb_username(args.wandb_usr)

if args.resume is not None:
    with open(resolve_resume_args_path(args.resume, args.start_epoch), 'rb') as f:
        checkpoint_args = pickle.load(f)
    args = merge_resume_args(args, checkpoint_args)

utils.create_folders(args, exist_ok=True)
print(args)

# Wandb config - only initialize on rank 0
if args.local_rank == 0:
    if args.no_wandb:
        mode = 'disabled'
    else:
        mode = 'online' if args.online else 'offline'
    kwargs = {'entity': args.wandb_usr, 'name': args.exp_name, 'project': 'e3_diffusion_geom', 'config': args,
              'settings': wandb.Settings(_disable_stats=True), 'reinit': True, 'mode': mode}
    wandb.init(**kwargs)
    wandb.save('*.txt')

data_dummy = next(iter(dataloaders['train']))

if len(args.conditioning) > 0:
    print(f'Conditioning on {args.conditioning}')
    property_norms = compute_mean_mad(dataloaders, args.conditioning, args.dataset) # 得到mean和mad
    context_dummy = prepare_context(args.conditioning, data_dummy, property_norms)
    context_node_nf = context_dummy.size(2)
else:
    context_node_nf = 0
    property_norms = None

args.context_node_nf = context_node_nf




gradnorm_queue = utils.Queue()
gradnorm_queue.add(3000)  # Add large value that will be flushed.


def main():
    # Create Latent Diffusion Model or Autoencoder
    if args.train_diffusion:
        model, nodes_dist, prop_dist = get_latent_diffusion(args, device, dataset_info, dataloaders['train'],
                                                            has_precomputed_reprs=True)
    else:
        model, nodes_dist, prop_dist = get_autoencoder(args, device, dataset_info, dataloaders['train'])

    model = model.to(device)
    optim = get_optim(args, model)

    if args.resume is not None:
        flow_state_dict = torch.load(resolve_resume_checkpoint_path(
            args.resume, args.start_epoch, 'generative_model_{epoch}.npy',
            ('generative_model.npy',), 'model'), map_location=device)
        optim_state_dict = torch.load(resolve_resume_checkpoint_path(
            args.resume, args.start_epoch, 'optim_{epoch}.npy',
            ('optim.npy',), 'optimizer'), map_location=device)
        model.load_state_dict(flow_state_dict)
        optim.load_state_dict(optim_state_dict)

    # Initialize DDP if enabled
    if args.ddp:
        if args.local_rank == 0:
            print(f'Training using {args.world_size} GPUs with DDP')
        model_ddp = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.local_rank], output_device=args.local_rank,
            find_unused_parameters=True
        )
    else:
        model_ddp = model

    # Initialize model copy for exponential moving average of params.
    if args.ema_decay > 0:
        model_ema = copy.deepcopy(model)
        ema = diffusion_utils.EMA(args.ema_decay)
        if args.resume is not None:
            ema_path = resolve_resume_checkpoint_path(
                args.resume, args.start_epoch, 'generative_model_ema_{epoch}.npy',
                ('generative_model_ema.npy',), 'EMA model', required=False)
            if ema_path is not None:
                model_ema.load_state_dict(torch.load(ema_path, map_location=device))
            else:
                print('EMA checkpoint not found; initializing EMA model from resumed model.')

        if args.ddp:
            model_ema_ddp = torch.nn.parallel.DistributedDataParallel(
                model_ema, device_ids=[args.local_rank], output_device=args.local_rank,
                find_unused_parameters=True
            )
        else:
            model_ema_ddp = model_ema
    else:
        ema = None
        model_ema = model
        model_ema_ddp = model_ddp

    best_nll_val = 1e8
    best_nll_test = 1e8
    if args.local_rank == 0:
        print(f"Start Training ...")
    for epoch in range(args.start_epoch, args.n_epochs):
        # Set epoch for DistributedSampler to ensure proper shuffling
        if args.ddp:
            if hasattr(dataloaders['train'], 'batch_sampler') and hasattr(dataloaders['train'].batch_sampler,
                                                                          'sampler'):
                if hasattr(dataloaders['train'].batch_sampler.sampler, 'set_epoch'):
                    dataloaders['train'].batch_sampler.sampler.set_epoch(epoch)
            elif hasattr(dataloaders['train'], 'sampler') and hasattr(dataloaders['train'].sampler, 'set_epoch'):
                dataloaders['train'].sampler.set_epoch(epoch)

        start_epoch = time.time()
        train_test.train_epoch(args, dataloaders['train'], epoch, model, model_ddp, model_ema, ema, device, dtype,
                               property_norms, optim, nodes_dist, gradnorm_queue, dataset_info,
                               prop_dist)
        if args.local_rank == 0:
            print(f"Epoch took {time.time() - start_epoch:.1f} seconds.")

        if epoch % args.test_epochs == 0:
            if args.local_rank == 0:
                if isinstance(model, en_diffusion.EnVariationalDiffusion) or isinstance(model,
                                                                                        en_diffusion_repa.EnVariationalDiffusionREPA):
                    wandb.log(model.log_info(), commit=True)

            if not args.break_train_epoch and args.local_rank == 0:
                train_test.analyze_and_save(epoch, model_ema, nodes_dist, args, device,
                                            dataset_info, prop_dist, n_samples=args.n_stability_samples)
            # if args.ddp:
            #     torch.distributed.barrier()
            if args.local_rank == 0:
                print(f"Analyzing molecule stability is Done")
            nll_val = train_test.test(args, dataloaders['val'], epoch, model_ema, device, dtype,
                                      property_norms, nodes_dist, partition='Val')
            nll_test = train_test.test(args, dataloaders['test'], epoch, model_ema, device, dtype,
                                       property_norms, nodes_dist, partition='Test')

            if nll_val < best_nll_val:
                best_nll_val = nll_val
                best_nll_test = nll_test
                if args.save_model and args.local_rank == 0:
                    args.current_epoch = epoch
                    utils.save_model(optim, 'outputs/%s/optim.npy' % args.exp_name)
                    utils.save_model(model, 'outputs/%s/generative_model.npy' % args.exp_name)
                    if args.ema_decay > 0:
                        utils.save_model(model_ema, 'outputs/%s/generative_model_ema.npy' % args.exp_name)
                    with open('outputs/%s/args.pickle' % args.exp_name, 'wb') as f:
                        pickle.dump(args, f)

            if args.save_model and args.local_rank == 0:
                utils.save_model(optim, 'outputs/%s/optim_%d.npy' % (args.exp_name, epoch))
                utils.save_model(model, 'outputs/%s/generative_model_%d.npy' % (args.exp_name, epoch))
                if args.ema_decay > 0:
                    utils.save_model(model_ema, 'outputs/%s/generative_model_ema_%d.npy' % (args.exp_name, epoch))
                with open('outputs/%s/args_%d.pickle' % (args.exp_name, epoch), 'wb') as f:
                    pickle.dump(args, f)

            if args.local_rank == 0:
                print('Val loss: %.4f \t Test loss:  %.4f' % (nll_val, nll_test))
                print('Best val loss: %.4f \t Best test loss:  %.4f' % (best_nll_val, best_nll_test))
                wandb.log({"Val loss ": nll_val}, commit=True)
                wandb.log({"Test loss ": nll_test}, commit=True)
                wandb.log({"Best cross-validated test loss ": best_nll_test}, commit=True)


if __name__ == "__main__":
    main()
