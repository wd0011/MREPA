# Rdkit import should be first, do not move it
try:
    from rdkit import Chem
except ModuleNotFoundError:
    pass
import copy
import utils
import argparse
import wandb
from configs.datasets_config import get_dataset_info
from os.path import join
from qm9 import dataset
from qm9.models import get_optim, get_model, get_autoencoder, get_latent_diffusion
from equivariant_diffusion import en_diffusion, en_diffusion_repa
from equivariant_diffusion.utils import assert_correctly_masked
from equivariant_diffusion import utils as flow_utils
import torch
import time
import pickle
from qm9.utils import prepare_context, compute_mean_mad
from resume_utils import merge_resume_args, resolve_resume_args_path, resolve_resume_checkpoint_path
from train_test import train_epoch, test, analyze_and_save

parser = argparse.ArgumentParser(description='E3Diffusion')
parser.add_argument('--exp_name', type=str, default='debug')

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

# Training complexity is O(1) (unaffected), but sampling complexity is O(steps).
parser.add_argument('--diffusion_steps', type=int, default=500)
parser.add_argument('--diffusion_noise_schedule', type=str, default='polynomial_2',
                    help='learned, cosine')
parser.add_argument('--diffusion_noise_precision', type=float, default=1e-5,
                    )
parser.add_argument('--diffusion_loss_type', type=str, default='l2',
                    help='vlb, l2')

parser.add_argument('--n_epochs', type=int, default=200)
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--lr', type=float, default=2e-4)
parser.add_argument('--brute_force', type=eval, default=False,
                    help='True | False')
parser.add_argument('--actnorm', type=eval, default=True,
                    help='True | False')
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
parser.add_argument('--nf', type=int, default=128,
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
parser.add_argument('--dataset', type=str, default='qm9',
                    help='qm9 | qm9_second_half | qm9_repa | qm9_repa_debug | qm9_repa_second_half (train only on the last 50K samples of the training dataset)')
parser.add_argument('--datadir', type=str, default='qm9/temp',
                    help='qm9 directory')
parser.add_argument('--filter_n_atoms', type=int, default=None,
                    help='When set to an integer value, QM9 will only contain molecules of that amount of atoms')
parser.add_argument('--dequantization', type=str, default='argmax_variational',
                    help='uniform | variational | argmax_variational | deterministic')
parser.add_argument('--n_report_steps', type=int, default=1)
parser.add_argument('--wandb_usr', type=str)
parser.add_argument('--no_wandb', action='store_true', help='Disable wandb')
parser.add_argument('--online', type=bool, default=True, help='True = wandb online -- False = wandb offline')
parser.add_argument('--no-cuda', action='store_true', default=False,
                    help='enables CUDA training')
parser.add_argument('--save_model', type=eval, default=True,
                    help='save model')
parser.add_argument('--generate_epochs', type=int, default=1,
                    help='save model')
parser.add_argument('--num_workers', type=int, default=0, help='Number of worker for the dataloader')
parser.add_argument('--test_epochs', type=int, default=10)
parser.add_argument('--data_augmentation', type=eval, default=False, help='use attention in the EGNN')
parser.add_argument("--conditioning", nargs='+', default=[],
                    help='arguments : homo | lumo | alpha | gap | mu | Cv' )

parser.add_argument('--resume', type=str, default=None,
                    help='')
parser.add_argument('--start_epoch', type=int, default=0,
                    help='')
parser.add_argument('--ema_decay', type=float, default=0.999,
                    help='Amount of EMA decay, 0 means off. A reasonable value'
                         ' is 0.999.')
parser.add_argument('--augment_noise', type=float, default=0)
parser.add_argument('--n_stability_samples', type=int, default=500,
                    help='Number of samples to compute the stability')
parser.add_argument('--normalize_factors', type=eval, default=[1, 4, 1],
                    help='normalize factors for [x, categorical, integer]')
parser.add_argument('--remove_h', action='store_true')
parser.add_argument('--include_charges', type=eval, default=True,
                    help='include atom charge or not')
parser.add_argument('--visualize_every_batch', type=int, default=1e8,
                    help="Can be used to visualize multiple times per epoch")
parser.add_argument('--normalization_factor', type=float, default=1,
                    help="Normalize the sum aggregation of EGNN")
parser.add_argument('--aggregation_method', type=str, default='sum',
                    help='"sum" or "mean"')

# <-- MREPA args
parser.add_argument('--alignment_layer', type=int, default=-1,
                    help='-1 aligns all layers using repa_layer_weighting; [1, n_layers] selects a 1-based layer')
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
parser.add_argument('--repa_layer_weighting', choices=['learned', 'uniform'],
                    default='learned',
                    help='Layer weighting for all-layer REPA; uniform requires alignment_layer=-1')
parser.add_argument('--repa_align_types', nargs='+', default=['node', 'edge', 'cls'],
                    choices=['node', 'edge', 'cls'],
                    help='REPA modalities to align. cls still requires cls_z_dim > 0.')
args = parser.parse_args()

dataset_info = get_dataset_info(args.dataset, args.remove_h)

atom_encoder = dataset_info['atom_encoder']
atom_decoder = dataset_info['atom_decoder']

# args, unparsed_args = parser.parse_known_args()
args.wandb_usr = utils.get_wandb_username(args.wandb_usr)

args.cuda = not args.no_cuda and torch.cuda.is_available()

# Initialize DDP if enabled
if args.ddp:
    torch.distributed.init_process_group(backend='nccl')
    args.local_rank = torch.distributed.get_rank()
    torch.cuda.set_device(args.local_rank)
    device = torch.device(f"cuda:{args.local_rank}")
    args.world_size = torch.distributed.get_world_size()
else:
    device = torch.device("cuda" if args.cuda else "cpu")
    args.local_rank = 0
    args.world_size = 1

dtype = torch.float32

if args.resume is not None:
    with open(resolve_resume_args_path(args.resume, args.start_epoch), 'rb') as f:
        checkpoint_args = pickle.load(f)
    args = merge_resume_args(args, checkpoint_args)
    print(args)

utils.create_folders(args)
# print(args)


# Wandb config
if args.no_wandb:
    mode = 'disabled'
else:
    mode = 'online' if args.online else 'offline'
kwargs = {'name': args.exp_name, 'project': 'e3_diffusion_qm9', 'config': args,
          'settings': wandb.Settings(_disable_stats=True), 'reinit': True, 'mode': mode}
wandb.init(**kwargs)
wandb.save('*.txt')

# Retrieve QM9 dataloaders
dataloaders, charge_scale = dataset.retrieve_dataloaders(args)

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

# Detect if data has precomputed representations (for REPA models)
has_precomputed_reprs = False
if 'repa' in args.model:
    has_precomputed_reprs = all(key in data_dummy for key in ['atomic_reprs', 'edge_reprs', 'cls_repr'])

# Create Latent Diffusion Model or Audoencoder
if args.train_diffusion:
    model, nodes_dist, prop_dist = get_latent_diffusion(args, device, dataset_info, dataloaders['train'], has_precomputed_reprs)
else:
    model, nodes_dist, prop_dist = get_autoencoder(args, device, dataset_info, dataloaders['train'])

# Validate REPA model requirements before creating model
if 'repa' in args.model:
    # Check if data contains either precomputed representations or unimol data
    has_precomputed_reprs = all(key in data_dummy for key in ['atomic_reprs', 'edge_reprs', 'cls_repr'])
    has_unimol_data = any(k.startswith('unimol_') for k in data_dummy.keys())

    if not (has_precomputed_reprs or has_unimol_data):
        raise ValueError(
            "When training REPA model, data must satisfy one of the following conditions:\n"
            "1. Contains precomputed representations: 'atomic_reprs', 'edge_reprs', 'cls_repr'\n"
            "2. Contains unimol data fields (starting with 'unimol_') for dynamic representation extraction\n"
            f"Current dataset '{args.dataset}' does not satisfy any condition.\n"
            "Please use a dataset with precomputed representations (e.g., 'qm9_repa'), or ensure unimol data is included during data loading."
        )

    if has_precomputed_reprs and has_unimol_data:
        print(
            "Warning: Data contains both precomputed representations and unimol data, will prioritize using unimol data for dynamic representation extraction")
    elif has_precomputed_reprs:
        print("Using precomputed pretrained model representations for training")

if prop_dist is not None:
    prop_dist.set_normalizer(property_norms)
model = model.to(device)
optim = get_optim(args, model)
# print(model)

gradnorm_queue = utils.Queue()
gradnorm_queue.add(3000)  # Add large value that will be flushed.


def check_mask_correct(variables, node_mask):
    for variable in variables:
        if len(variable) > 0:
            assert_correctly_masked(variable, node_mask)


def main():
    if args.resume is not None:
        model_path = resolve_resume_checkpoint_path(
            args.resume,
            args.start_epoch,
            epoch_pattern='generative_model_{epoch}.npy',
            fallback_names=('generative_model.npy', 'flow.npy'),
            label='model',
        )
        optim_path = resolve_resume_checkpoint_path(
            args.resume,
            args.start_epoch,
            epoch_pattern='optim_{epoch}.npy',
            fallback_names=('optim.npy',),
            label='optimizer',
        )
        print(f'Resuming model from {model_path}')
        print(f'Resuming optimizer from {optim_path}')
        flow_state_dict = torch.load(model_path)
        optim_state_dict = torch.load(optim_path)
        model.load_state_dict(flow_state_dict)
        optim.load_state_dict(optim_state_dict)

    # Initialize DDP if enabled and possible.
    if args.ddp and args.world_size > 1:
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
        ema = flow_utils.EMA(args.ema_decay)
        if args.resume is not None:
            ema_path = resolve_resume_checkpoint_path(
                args.resume,
                args.start_epoch,
                epoch_pattern='generative_model_ema_{epoch}.npy',
                fallback_names=('generative_model_ema.npy',),
                label='EMA model',
                required=False,
            )
            if ema_path is not None:
                print(f'Resuming EMA model from {ema_path}')
                model_ema.load_state_dict(torch.load(ema_path))
            else:
                print('EMA checkpoint not found; initializing EMA model from resumed model.')

        if args.ddp and args.world_size > 1:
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
    for epoch in range(args.start_epoch, args.n_epochs):
        start_epoch = time.time()
        train_epoch(args=args, loader=dataloaders['train'], epoch=epoch, model=model, model_ddp=model_ddp,
                    model_ema=model_ema, ema=ema, device=device, dtype=dtype, property_norms=property_norms,
                    nodes_dist=nodes_dist, dataset_info=dataset_info,
                    gradnorm_queue=gradnorm_queue, optim=optim, prop_dist=prop_dist)
        
        if args.local_rank == 0:
            print(f"Epoch took {time.time() - start_epoch:.1f} seconds.")

        if epoch % args.test_epochs == 0:
            if args.local_rank == 0:
                if isinstance(model, en_diffusion.EnVariationalDiffusion) or isinstance(model, en_diffusion_repa.EnVariationalDiffusionREPA):
                    wandb.log(model.log_info(), commit=True)

                if not args.break_train_epoch and args.train_diffusion:
                    analyze_and_save(args=args, epoch=epoch, model_sample=model_ema, nodes_dist=nodes_dist,
                                     dataset_info=dataset_info, device=device,
                                     prop_dist=prop_dist, n_samples=args.n_stability_samples)
            nll_val = test(args=args, loader=dataloaders['valid'], epoch=epoch, eval_model=model_ema_ddp,
                           partition='Val', device=device, dtype=dtype, nodes_dist=nodes_dist,
                           property_norms=property_norms)
            nll_test = test(args=args, loader=dataloaders['test'], epoch=epoch, eval_model=model_ema_ddp,
                            partition='Test', device=device, dtype=dtype,
                            nodes_dist=nodes_dist, property_norms=property_norms)

            if nll_val < best_nll_val:
                best_nll_val = nll_val
                best_nll_test = nll_test
                if args.save_model:
                    args.current_epoch = epoch + 1
                    utils.save_model(optim, 'outputs/%s/optim.npy' % args.exp_name)
                    utils.save_model(model, 'outputs/%s/generative_model.npy' % args.exp_name)
                    if args.ema_decay > 0:
                        utils.save_model(model_ema, 'outputs/%s/generative_model_ema.npy' % args.exp_name)
                    with open('outputs/%s/args.pickle' % args.exp_name, 'wb') as f:
                        pickle.dump(args, f)

                if args.save_model:
                    utils.save_model(optim, 'outputs/%s/optim_%d.npy' % (args.exp_name, epoch))
                    utils.save_model(model, 'outputs/%s/generative_model_%d.npy' % (args.exp_name, epoch))
                    if args.ema_decay > 0:
                        utils.save_model(model_ema, 'outputs/%s/generative_model_ema_%d.npy' % (args.exp_name, epoch))
                    with open('outputs/%s/args_%d.pickle' % (args.exp_name, epoch), 'wb') as f:
                        pickle.dump(args, f)
            print('Val loss: %.4f \t Test loss:  %.4f' % (nll_val, nll_test))
            print('Best val loss: %.4f \t Best test loss:  %.4f' % (best_nll_val, best_nll_test))
            wandb.log({"Val loss ": nll_val}, commit=True)
            wandb.log({"Test loss ": nll_test}, commit=True)
            wandb.log({"Best cross-validated test loss ": best_nll_test}, commit=True)


if __name__ == "__main__":
    main()
