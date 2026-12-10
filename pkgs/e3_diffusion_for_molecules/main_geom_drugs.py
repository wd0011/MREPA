"""EDM Base GEOM-Drugs training entrypoint (single process or torchrun DDP)."""
import argparse


def build_arg_parser():
    parser = argparse.ArgumentParser(description='e3_diffusion')
    parser.add_argument('--exp_name', type=str, default='debug_10')
    parser.add_argument('--model', type=str, default='egnn_dynamics',
                        help='our_dynamics | schnet | simple_dynamics | '
                             'kernel_dynamics | egnn_dynamics |gnn_dynamics')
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
    parser.add_argument('--dp', type=eval, default=True,
                        help='True | False')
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
    parser.add_argument('--generate_epochs', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=0,
                        help='Number of worker for the dataloader')
    parser.add_argument('--test_epochs', type=int, default=1)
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
    parser.add_argument('--ema_decay', type=float, default=0,           # TODO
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
    parser.add_argument('--geom_data_file', default='./data/geom/geom_drugs_1.npy')
    parser.add_argument('--val_proportion', type=float, default=0.1)
    parser.add_argument('--test_proportion', type=float, default=0.1)
    from geom_distributed import add_distributed_args
    return add_distributed_args(parser)


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    from geom_training import run
    run(args)


if __name__ == '__main__':
    main()
