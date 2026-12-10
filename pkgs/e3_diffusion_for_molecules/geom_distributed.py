"""Process-local GEOM data loading and distributed training utilities."""
import os
import random
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DistributedSampler, Sampler


def boolean(value):
    if isinstance(value, bool):
        return value
    if value.lower() not in ('true', 'false'):
        raise ValueError('Expected True or False')
    return value.lower() == 'true'


def add_distributed_args(parser):
    parser.add_argument('--ddp', type=boolean, nargs='?', const=True, default=False)
    parser.add_argument('--ddp_backend', choices=['nccl', 'gloo'], default=None)
    parser.add_argument('--ddp_timeout', type=int, default=3600)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume_epoch', type=int, default=None,
                        help='Resume this numbered checkpoint; default resumes the saved best checkpoint.')
    parser.add_argument('--prefetch_factor', type=int, default=2)
    parser.add_argument('--eval_num_workers', type=int, default=0,
                        help='Held-out raw geometry workers per rank; independent of training workers.')
    parser.add_argument('--persistent_workers', type=boolean, default=True)
    parser.add_argument('--pin_memory', type=boolean, default=True)
    parser.add_argument('--max_train_batches', type=int, default=None,
                        help='Debug/smoke limit per rank; omit for formal training.')
    return parser


def initialize(args):
    args.cuda = not args.no_cuda and torch.cuda.is_available()
    args.rank = int(os.environ.get('RANK', '0')) if args.ddp else 0
    args.local_rank = int(os.environ.get('LOCAL_RANK', '0')) if args.ddp else 0
    args.world_size = int(os.environ.get('WORLD_SIZE', '1')) if args.ddp else 1
    if int(os.environ.get('WORLD_SIZE', '1')) > 1 and not args.ddp:
        raise ValueError('torchrun requires --ddp to avoid independent duplicate training runs.')
    if args.cuda:
        torch.cuda.set_device(args.local_rank)
        device = torch.device('cuda', args.local_rank)
    else:
        device = torch.device('cpu')
    if args.ddp:
        backend = args.ddp_backend or ('nccl' if args.cuda else 'gloo')
        dist.init_process_group(backend=backend, timeout=timedelta(seconds=args.ddp_timeout))
    args.global_batch_size = args.batch_size * args.world_size
    random.seed(args.seed + args.rank)
    np.random.seed(args.seed + args.rank)
    torch.manual_seed(args.seed + args.rank)
    return device


def cleanup():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_main(args):
    return getattr(args, 'rank', 0) == 0


def run_rank_zero(args, action):
    """Synchronize side effects and propagate rank-0 failures to every rank."""
    error = [None]
    result = None
    if is_main(args):
        try:
            result = action()
        except Exception as exc:
            if not getattr(args, 'ddp', False):
                raise
            error[0] = f'{type(exc).__name__}: {exc}'
    if getattr(args, 'ddp', False):
        dist.broadcast_object_list(error, src=0)
    if error[0] is not None:
        raise RuntimeError(f'Rank 0 action failed: {error[0]}')
    return result


class EvaluationShardSampler(Sampler):
    """No padding: each held-out example contributes to the global metric once."""
    def __init__(self, data, rank, world_size):
        self.indices = range(rank, len(data), world_size)

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


def make_sampler(data, split, rank, world_size, seed=42):
    if split == 'train':
        return DistributedSampler(data, num_replicas=world_size, rank=rank,
                                  shuffle=True, seed=seed, drop_last=False)
    return EvaluationShardSampler(data, rank, world_size)


def loader_options(args):
    workers = args.num_workers
    if workers < 0 or getattr(args, 'prefetch_factor', 2) < 1:
        raise ValueError('num_workers must be nonnegative and prefetch_factor positive.')
    options = {'num_workers': workers, 'pin_memory': getattr(args, 'pin_memory', True)}
    if workers:
        options.update(prefetch_factor=getattr(args, 'prefetch_factor', 2),
                       persistent_workers=getattr(args, 'persistent_workers', True),
                       multiprocessing_context='spawn')
    return options


def reduce_mean(total, count, device, distributed=False):
    values = torch.stack((torch.as_tensor(total, dtype=torch.float64, device=device).detach(),
                          torch.as_tensor(count, dtype=torch.float64, device=device)))
    if distributed:
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
    if values[1].item() == 0:
        raise ValueError('Cannot evaluate an empty global dataset.')
    return (values[0] / values[1]).item()


def wrap_training_model(model, args, device):
    if args.ddp:
        kwargs = {'device_ids': [args.local_rank], 'output_device': args.local_rank} if args.cuda else {}
        # Layer weights are inactive during warmup and alignment branches can be disabled.
        return torch.nn.parallel.DistributedDataParallel(
            model, find_unused_parameters=(args.model == 'egnn_repa_dynamics'),
            broadcast_buffers=False, **kwargs)
    if args.dp and args.cuda and torch.cuda.device_count() > 1:
        if args.model == 'egnn_repa_dynamics':
            raise ValueError('MREPA multi-GPU requires --ddp; DP cannot split flattened teacher targets.')
        return torch.nn.DataParallel(model)
    return model
