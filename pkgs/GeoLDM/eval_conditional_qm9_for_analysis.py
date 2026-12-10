import argparse
from os.path import join
import os
import random
import numpy as np
import torch
import pickle
import ast
from qm9.models import get_model, get_autoencoder, get_latent_diffusion
from configs.datasets_config import get_dataset_info
from qm9 import dataset
from qm9.utils import compute_mean_mad
from qm9.sampling import sample
from qm9.property_prediction.main_qm9_prop import test, test_and_return_generations
from qm9.property_prediction import main_qm9_prop
from qm9.sampling import sample_chain, sample, sample_sweep_conditional
import qm9.visualizer as vis


def seed_everything(seed):
    # 1. 设置 Python 自身的随机种子
    random.seed(seed)

    # 2. 设置 NumPy 的随机种子
    np.random.seed(seed)

    # 3. 设置 PyTorch CPU 的随机种子
    torch.manual_seed(seed)

    # 4. 设置 PyTorch GPU 的随机种子 (如果使用 CUDA)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # 如果使用多张显卡

    # 5. 启用 cuDNN 确定性算法并关闭 benchmark。
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_random_seed_list(seed_values):
    if seed_values is None or len(seed_values) == 0:
        return [42]

    if isinstance(seed_values, int):
        return [seed_values]

    if isinstance(seed_values, str):
        seed_values = [seed_values]

    if len(seed_values) > 1 and str(seed_values[0]).strip().startswith('['):
        seed_values = [' '.join(str(value) for value in seed_values)]

    seeds = []
    for value in seed_values:
        if isinstance(value, int):
            seeds.append(value)
            continue

        text = str(value).strip()
        if not text:
            continue

        if text.startswith('['):
            parsed = ast.literal_eval(text)
            if not isinstance(parsed, (list, tuple)):
                raise ValueError(f'Expected random_seed list, got {text}')
            seeds.extend(int(seed) for seed in parsed)
        elif ',' in text:
            seeds.extend(int(seed.strip()) for seed in text.split(',') if seed.strip())
        else:
            seeds.append(int(text))

    if not seeds:
        return [42]
    return seeds


def resolve_seed_analysis_path(exp_name, seed):
    return os.path.join('outputs', exp_name, 'analysis', f'seed_{seed}')


def get_classifier(dir_path='', device='cpu'):
    with open(join(dir_path, 'args.pickle'), 'rb') as f:
        args_classifier = pickle.load(f)
    args_classifier.device = device
    args_classifier.model_name = 'egnn'
    classifier = main_qm9_prop.get_model(args_classifier)
    classifier_state_dict = torch.load(join(dir_path, 'best_checkpoint.npy'), map_location=torch.device('cpu'))
    classifier.load_state_dict(classifier_state_dict)

    return classifier


def get_args_gen(dir_path, load_epoch=None):
    if load_epoch is not None:
        args_fn = f'args_{load_epoch}.pickle'
    else:
        args_fn = 'args.pickle'
    with open(join(dir_path, args_fn), 'rb') as f:
        args_gen = pickle.load(f)
    assert (args_gen.dataset == 'qm9_second_half') or (args_gen.dataset == 'qm9_repa_second_half')

    # Add missing args!
    if not hasattr(args_gen, 'normalization_factor'):
        args_gen.normalization_factor = 1
    if not hasattr(args_gen, 'aggregation_method'):
        args_gen.aggregation_method = 'sum'
    return args_gen


def get_generator(dir_path, dataloaders, device, args_gen, property_norms, load_epoch=None):
    dataset_info = get_dataset_info(args_gen.dataset, args_gen.remove_h)

    # For evaluation/generation, we don't need to load repr_model
    # Set has_precomputed_reprs=True to skip repr_model initialization
    has_precomputed_reprs = True

    model, nodes_dist, prop_dist = get_latent_diffusion(
        args_gen, device, dataset_info, dataloaders['train'], has_precomputed_reprs)
    if load_epoch is not None:
        epoch_suffix = f'_{load_epoch}'
    else:
        epoch_suffix = ''
    fn = f'generative_model_ema{epoch_suffix}.npy' if args_gen.ema_decay > 0 else f'generative_model{epoch_suffix}.npy'
    model_state_dict = torch.load(join(dir_path, fn), map_location='cpu')
    model.load_state_dict(model_state_dict)

    # The following function be computes the normalization parameters using the 'valid' partition

    if prop_dist is not None:
        prop_dist.set_normalizer(property_norms)
    return model.to(device), nodes_dist, prop_dist, dataset_info


def get_dataloader(args_gen):
    args_gen.ddp = False
    dataloaders, charge_scale = dataset.retrieve_dataloaders(args_gen)
    return dataloaders


class DiffusionDataloader:
    def __init__(self, args_gen, model, nodes_dist, prop_dist, device, unkown_labels=False,
                 batch_size=1, iterations=200):
        self.args_gen = args_gen
        self.model = model
        self.nodes_dist = nodes_dist
        self.prop_dist = prop_dist
        self.batch_size = batch_size
        self.iterations = iterations
        self.device = device
        self.unkown_labels = unkown_labels
        self.dataset_info = get_dataset_info(self.args_gen.dataset, self.args_gen.remove_h)
        self.i = 0

    def __iter__(self):
        return self

    def sample(self):
        nodesxsample = self.nodes_dist.sample(self.batch_size)
        context = self.prop_dist.sample_batch(nodesxsample).to(self.device)
        self.model.eval()
        one_hot, charges, x, node_mask = sample(self.args_gen, self.device, self.model,
                                                self.dataset_info, self.prop_dist, nodesxsample=nodesxsample,
                                                context=context)

        node_mask = node_mask.squeeze(2)
        context = context.squeeze(1)

        # edge_mask
        bs, n_nodes = node_mask.size()
        edge_mask = node_mask.unsqueeze(1) * node_mask.unsqueeze(2)
        diag_mask = ~torch.eye(edge_mask.size(1), dtype=torch.bool).unsqueeze(0)
        diag_mask = diag_mask.to(self.device)
        edge_mask *= diag_mask
        edge_mask = edge_mask.view(bs * n_nodes * n_nodes, 1)

        prop_key = self.prop_dist.properties[0]
        if self.unkown_labels:
            context[:] = self.prop_dist.normalizer[prop_key]['mean']
        else:
            context = context * self.prop_dist.normalizer[prop_key]['mad'] + self.prop_dist.normalizer[prop_key]['mean']
        data = {
            'positions': x.detach(),
            'atom_mask': node_mask.detach(),
            'edge_mask': edge_mask.detach(),
            'one_hot': one_hot.detach(),
            'charges': charges.detach(),
            prop_key: context.detach()
        }
        return data

    def __next__(self):
        if self.i <= self.iterations:
            self.i += 1
            return self.sample()
        else:
            self.i = 0
            raise StopIteration

    def __len__(self):
        return self.iterations


def main_quantitative(args):
    # Get classifier
    # if args.task == "numnodes":
    #    class_dir = args.classifiers_path[:-6] + "numnodes_%s" % args.property
    # else:
    class_dir = args.classifiers_path
    classifier = get_classifier(class_dir).to(args.device)

    # Get generator and dataloader used to train the generator and evalute the classifier
    args_gen = get_args_gen(args.generators_path, args.load_epoch)

    # Careful with this -->
    if not hasattr(args_gen, 'diffusion_noise_precision'):
        args_gen.normalization_factor = 1e-4
    if not hasattr(args_gen, 'normalization_factor'):
        args_gen.normalization_factor = 1
    if not hasattr(args_gen, 'aggregation_method'):
        args_gen.aggregation_method = 'sum'

    dataloaders = get_dataloader(args_gen)
    property_norms = compute_mean_mad(dataloaders, args_gen.conditioning, args_gen.dataset)
    model, nodes_dist, prop_dist, dataset_info = get_generator(args.generators_path, dataloaders,
                                                    args.device, args_gen, property_norms, args.load_epoch)

    # Create a dataloader with the generator

    mean, mad = property_norms[args.property]['mean'], property_norms[args.property]['mad']

    if args.task == 'edm':
        for random_seed in args.random_seed:
            print(f'Generating and evaluating conditional samples with random_seed {random_seed}')
            seed_everything(random_seed)
            output_path = resolve_seed_analysis_path(args.exp_name, random_seed)
            os.makedirs(output_path, exist_ok=True)
            diffusion_dataloader = DiffusionDataloader(
                args_gen, model, nodes_dist, prop_dist, args.device,
                batch_size=args.batch_size, iterations=args.iterations)
            print("EDM: We evaluate the classifier on our generated samples")
            # loss = test(classifier, 0, diffusion_dataloader, mean, mad, args.property, args.device, 1, args.debug_break)
            loss, output_df = test_and_return_generations(
                classifier, diffusion_dataloader, mean, mad, args.property,
                args.device, dataset_info, 1, args.debug_break,
                output_dir=output_path + os.sep)
            output_df.to_csv(os.path.join(output_path, 'mol_statistics.csv'), index=False)
            print(
                f"Loss classifier on Generated samples at exp {args.exp_name} "
                f"seed {random_seed} is : %.4f" % loss)
    elif args.task == 'qm9_second_half':
        print("qm9_second_half: We evaluate the classifier on QM9")
        loss = test(classifier, 0, dataloaders['train'], mean, mad, args.property, args.device, args.log_interval,
                    args.debug_break)
        print("Loss classifier on qm9_second_half: %.4f" % loss)
    elif args.task == 'naive':
        print("Naive: We evaluate the classifier on QM9")
        length = dataloaders['train'].dataset.data[args.property].size(0)
        idxs = torch.randperm(length)
        dataloaders['train'].dataset.data[args.property] = dataloaders['train'].dataset.data[args.property][idxs]
        loss = test(classifier, 0, dataloaders['train'], mean, mad, args.property, args.device, args.log_interval,
                    args.debug_break)
        print("Loss classifier on naive: %.4f" % loss)
    # elif args.task == 'numnodes':
    #    print("Numnodes: We evaluate the numnodes classifier on EDM samples")
    #    diffusion_dataloader = DiffusionDataloader(args_gen, model, nodes_dist, prop_dist, device,
    #                                               batch_size=args.batch_size, iterations=args.iterations)
    #    loss = test(classifier, 0, diffusion_dataloader, mean, mad, args.property, args.device, 1, args.debug_break)
    #    print("Loss numnodes classifier on EDM generated samples: %.4f" % loss)


def save_and_sample_conditional(args, device, model, prop_dist, dataset_info, epoch=0, id_from=0):
    one_hot, charges, x, node_mask = sample_sweep_conditional(args, device, model, dataset_info, prop_dist)
    output_path = getattr(args, 'analysis_output_path', os.path.join('outputs', args.exp_name, 'analysis'))
    run_path = os.path.join(output_path, f'run{epoch}') + os.sep

    vis.save_xyz_file(
        run_path, one_hot, charges, x, dataset_info,
        id_from, name='conditional', node_mask=node_mask)

    vis.visualize_chain(run_path, dataset_info, wandb=None, mode='conditional', spheres_3d=True)

    return one_hot, charges, x


def main_qualitative(args):
    args_gen = get_args_gen(args.generators_path, args.load_epoch)
    dataloaders = get_dataloader(args_gen)
    property_norms = compute_mean_mad(dataloaders, args_gen.conditioning, args_gen.dataset)
    model, nodes_dist, prop_dist, dataset_info = get_generator(args.generators_path,
                                                               dataloaders, args.device, args_gen,
                                                               property_norms, args.load_epoch)

    output_exp_name = getattr(args_gen, 'exp_name', args.exp_name)
    for random_seed in args.random_seed:
        print(f'Generating conditional sweeps with random_seed {random_seed}')
        seed_everything(random_seed)
        args_gen.analysis_output_path = resolve_seed_analysis_path(output_exp_name, random_seed)
        for i in range(args.n_sweeps):
            print("Sampling sweep %d/%d" % (i + 1, args.n_sweeps))
            save_and_sample_conditional(args_gen, args.device, model, prop_dist, dataset_info, epoch=i, id_from=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_name', type=str, default='debug_alpha')
    parser.add_argument('--generators_path', type=str, default='outputs/exp_cond_alpha_pretrained')
    parser.add_argument('--classifiers_path', type=str,
                        default='qm9/property_prediction/outputs/exp_class_alpha_pretrained')
    parser.add_argument('--property', type=str, default='alpha',
                        help="'alpha', 'homo', 'lumo', 'gap', 'mu', 'Cv'")
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='enables CUDA training')
    parser.add_argument('--cuda_id', type=int, default=0,
                        help='CUDA Device ID')
    parser.add_argument('--debug_break', type=eval, default=False,
                        help='break point or not')
    parser.add_argument('--log_interval', type=int, default=5,
                        help='break point or not')
    parser.add_argument('--random_seed', nargs='*', default=None,
                        help='Random seed list for generation, e.g. 42 43 or [42,43].')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='break point or not')
    parser.add_argument('--iterations', type=int, default=20,
                        help='break point or not')
    parser.add_argument('--task', type=str, default='qualitative',
                        help='naive, edm, qm9_second_half, qualitative')
    parser.add_argument('--n_sweeps', type=int, default=10,
                        help='number of sweeps for the qualitative conditional experiment')
    parser.add_argument('--load_epoch', type=int, default=None,
                        help='Load checkpoint at specific epoch. If not set, load default files.')

    args = parser.parse_args()
    args.cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device(f"cuda:{args.cuda_id}" if args.cuda else "cpu")
    args.device = device
    args.random_seed = parse_random_seed_list(args.random_seed)
    seed_everything(42)
    if args.task == 'qualitative':
        main_qualitative(args)
    else:
        main_quantitative(args)
