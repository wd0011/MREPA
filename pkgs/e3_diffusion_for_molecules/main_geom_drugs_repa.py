"""Train EDM with training-time REPA on processed one-conformer GEOM-Drugs data.

The plain GEOM-Drugs entrypoint remains ``main_geom_drugs.py``.  This entry
expects precomputed UniMol representations under ``--repa_geom_root`` and
never requests those representations during sampling or evaluation.
"""

# RDKit must be imported before modules that may initialize its bindings.
try:
    from rdkit import Chem  # noqa: F401
except ModuleNotFoundError:
    pass

import argparse




REPA_BATCH_KEYS = (
    'atomic_reprs', 'edge_reprs', 'cls_repr', 'repa_node_mask', 'repa_edge_mask'
)


def build_arg_parser():
    parser = argparse.ArgumentParser(description='EDM REPA training on GEOM-Drugs')
    parser.add_argument('--exp_name', type=str, default='edm_geom_drugs_repa')
    parser.add_argument('--model', type=str, default='egnn_repa_dynamics',
                        choices=['egnn_repa_dynamics'])
    parser.add_argument('--dataset', type=str, default='geom')
    parser.add_argument('--repa_geom_data_file', type=str,
                        default='./data/geom/geom_drugs_1.npy')
    parser.add_argument('--repa_geom_root', type=str, default='./data/geom')
    parser.add_argument('--val_proportion', type=float, default=0.1)
    parser.add_argument('--test_proportion', type=float, default=0.1)
    parser.add_argument('--filter_molecule_size', type=int, default=None)
    parser.add_argument('--sequential', action='store_true')

    parser.add_argument('--probabilistic_model', type=str, default='diffusion')
    parser.add_argument('--diffusion_steps', type=int, default=500)
    parser.add_argument('--diffusion_noise_schedule', type=str, default='polynomial_2')
    parser.add_argument('--diffusion_loss_type', type=str, default='l2')
    parser.add_argument('--diffusion_noise_precision', type=float, default=1e-5)
    parser.add_argument('--n_epochs', type=int, default=10000)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--break_train_epoch', type=eval, default=False)
    parser.add_argument('--dp', type=eval, default=True)
    parser.add_argument('--condition_time', type=eval, default=True)
    parser.add_argument('--clip_grad', type=eval, default=True)
    parser.add_argument('--trace', type=str, default='hutch')
    parser.add_argument('--n_layers', type=int, default=6)
    parser.add_argument('--inv_sublayers', type=int, default=1)
    parser.add_argument('--nf', type=int, default=192)
    parser.add_argument('--tanh', type=eval, default=True)
    parser.add_argument('--attention', type=eval, default=True)
    parser.add_argument('--norm_constant', type=float, default=1)
    parser.add_argument('--sin_embedding', type=eval, default=False)
    parser.add_argument('--ode_regularization', type=float, default=1e-3)
    parser.add_argument('--dequantization', type=str, default='argmax_variational')
    parser.add_argument('--n_report_steps', type=int, default=50)
    parser.add_argument('--wandb_usr', type=str)
    parser.add_argument('--no_wandb', action='store_true')
    parser.add_argument('--online', type=bool, default=True)
    parser.add_argument('--no-cuda', action='store_true', default=False)
    parser.add_argument('--save_model', type=eval, default=True)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--test_epochs', type=int, default=20)
    parser.add_argument('--data_augmentation', type=eval, default=False)
    parser.add_argument('--conditioning', nargs='+', default=[])
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--start_epoch', type=int, default=0)
    parser.add_argument('--ema_decay', type=float, default=0)
    parser.add_argument('--augment_noise', type=float, default=0)
    parser.add_argument('--n_stability_samples', type=int, default=20)
    parser.add_argument('--normalize_factors', type=eval, default=[1, 4, 10])
    parser.add_argument('--remove_h', action='store_true')
    parser.add_argument('--include_charges', type=eval, default=False)
    parser.add_argument('--visualize_every_batch', type=int, default=5000)
    parser.add_argument('--normalization_factor', type=float, default=100)
    parser.add_argument('--aggregation_method', type=str, default='sum')

    parser.add_argument('--alignment_layer', type=int, default=-1,
                        help='-1 aligns all layers; positive values are one-based layer indices')
    parser.add_argument('--align_factor', type=float, default=0.5)
    parser.add_argument('--repa_align_types', nargs='+', default=['node', 'edge', 'cls'],
                        choices=['node', 'edge', 'cls'])
    parser.add_argument('--repa_projector_dim', type=int, default=512)
    parser.add_argument('--repa_node_z_dim', type=int, default=1536)
    parser.add_argument('--repa_edge_z_dim', type=int, default=512)
    parser.add_argument('--repa_cls_z_dim', type=int, default=1536)
    parser.add_argument('--repa_entropy_weight', type=float, default=5e-4)
    parser.add_argument('--repa_use_kl_to_uniform', type=eval, default=True)
    from geom_distributed import add_distributed_args
    return add_distributed_args(parser)


from geom_training import build_dataloaders


def validate_repa_batch(batch, args):
    missing = [key for key in REPA_BATCH_KEYS if key not in batch]
    if missing:
        raise KeyError(f'GEOM-REPA collate is missing required fields: {missing}')
    expected_dims = {
        'atomic_reprs': args.repa_node_z_dim,
        'edge_reprs': args.repa_edge_z_dim,
        'cls_repr': args.repa_cls_z_dim,
    }
    for key, expected_dim in expected_dims.items():
        if batch[key].shape[-1] != expected_dim:
            raise ValueError(
                f'{key} has dimension {batch[key].shape[-1]}, but its REPA argument is {expected_dim}.'
            )
    if batch['atomic_reprs'].shape[0] != int(batch['repa_node_mask'].sum()):
        raise ValueError('atomic_reprs rows do not match the heavy-atom node mask.')
    if batch['edge_reprs'].shape[0] != int(batch['repa_edge_mask'].sum()):
        raise ValueError('edge_reprs rows do not match the heavy-heavy edge mask.')


from geom_training import restore_checkpoint_args


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    from geom_training import run
    run(args)


if __name__ == '__main__':
    main()
