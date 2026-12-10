# Rdkit import should be first, do not move it
try:
    from rdkit import Chem
except ModuleNotFoundError:
    pass
import utils
import argparse
from qm9 import dataset
from qm9.models import get_model, get_autoencoder, get_latent_diffusion
import os
import json
from equivariant_diffusion.utils import assert_mean_zero_with_mask, remove_mean_with_mask,\
    assert_correctly_masked
import torch
import time
import pickle
import ast
from configs.datasets_config import get_dataset_info
from os.path import join
import random
import numpy as np
from fcd_torch import FCD as FCDMetric
from qm9.sampling import sample
from qm9.analyze import analyze_stability_for_molecules, analyze_node_distribution
from qm9.utils import prepare_context, compute_mean_mad
from qm9 import visualizer as qm9_visualizer
import qm9.losses as losses

try:
    from qm9 import rdkit_functions
except ModuleNotFoundError:
    print('Not importing rdkit functions.')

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

def check_mask_correct(variables, node_mask):
    for variable in variables:
        assert_correctly_masked(variable, node_mask)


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


def resolve_seed_output_path(model_path, seed):
    seed_path = join(str(model_path), 'eval', f'seed_{seed}')
    if isinstance(model_path, os.PathLike):
        return type(model_path)(seed_path)
    return seed_path


def compute_fcd_test(rdkit_metrics, dataset_info, args, device, metric_cls=FCDMetric):
    if rdkit_metrics is None or rdkit_metrics[-1] is None:
        print('Cannot compute FCD because generated SMILES are unavailable.')
        return None

    test_smiles = get_test_smiles(dataset_info, args)
    kwargs_fcd = {'n_jobs': 24, 'device': device, 'batch_size': 512}
    ptest = metric_cls(**kwargs_fcd).precalc(test_smiles)
    fcd_test = metric_cls(**kwargs_fcd)(gen=rdkit_metrics[-1], pref=ptest)
    print(f'FCD test is {fcd_test}')
    return fcd_test


def build_eval_outputs(val_nll, test_nll, fcd_test, stability_dict, rdkit_scores):
    outputs = {
        'val_nll': val_nll,
        'test_nll': test_nll,
        'FCD_test': fcd_test,
    }
    if rdkit_scores is not None:
        outputs.update({
            'Validity': rdkit_scores[0],
            'Uniqueness_over_Validity': rdkit_scores[1],
            'Novelty_over_uniqueness': rdkit_scores[2],
        })
    else:
        outputs.update({
            'Validity': None,
            'Uniqueness_over_Validity': None,
            'Novelty_over_uniqueness': None,
        })
    outputs.update(stability_dict)
    return outputs


def write_eval_log_json(output_path, outputs):
    os.makedirs(output_path, exist_ok=True)
    with open(join(output_path, "eval_log.json"), "w", encoding="utf-8") as f:
        json.dump(outputs, f, ensure_ascii=False, indent=2)


def compute_test_smiles(dataset_name, remove_h, args):
    class StaticArgs:
        def __init__(self, dataset, remove_h):
            self.dataset = dataset
            self.batch_size = 1  # must one for molecule to smiles
            self.num_workers = 1
            self.filter_n_atoms = None
            self.datadir = getattr(args, 'datadir', 'qm9/temp')
            self.remove_h = remove_h
            self.include_charges = True # for unconditional generation
            self.model = args.model
            self.device = args.device
            self.sequential = getattr(args, 'sequential', False)
            self.filter_molecule_size = getattr(args, 'filter_molecule_size', None)

    args_dataset = StaticArgs(dataset_name, remove_h)
    dataloaders, charge_scale = dataset.retrieve_dataloaders(args_dataset)
    dataset_info = get_dataset_info(args_dataset.dataset, args_dataset.remove_h)
    if 'geom' in dataset_name:
        n_types = len(dataset_info['atom_decoder'])
    else:
        n_types = 4 if remove_h else 5
    mols_smiles = []
    for i, data in enumerate(dataloaders['test']):
        positions = data['positions'][0].view(-1, 3).numpy()
        one_hot = data['one_hot'][0].view(-1, n_types).type(torch.float32)
        atom_type = torch.argmax(one_hot, dim=1).numpy()

        mol = rdkit_functions.build_molecule(torch.tensor(positions), torch.tensor(atom_type), dataset_info)
        mol = rdkit_functions.mol2smiles(mol)
        if mol is not None:
            mols_smiles.append(mol)
        if i % 1000 == 0:
            print("\tConverting QM9 dataset to SMILES {0:.2%}".format(float(i) / len(dataloaders['test'])))
    return mols_smiles

def get_test_smiles(dataset_info, args):
    dataset_name = dataset_info['name']
    remove_h = not dataset_info['with_h']
    if remove_h:
        pickle_name = dataset_name + '_test' + '_noH'
    else:
        pickle_name = dataset_name + '_test'

    datadir = getattr(args, 'datadir', 'qm9/temp')
    file_name = join(datadir, '%s_smiles.pickle' % pickle_name)

    try:
        with open(file_name, 'rb') as f:
            qm9_smiles = pickle.load(f)
        return qm9_smiles
    except OSError:
        try:
            os.makedirs(datadir, exist_ok=True)
        except:
            pass
        qm9_smiles = compute_test_smiles(dataset_name, remove_h=not dataset_info['with_h'], args=args)
        with open(file_name, 'wb') as f:
            pickle.dump(qm9_smiles, f)
        return qm9_smiles


def analyze_and_save(args, eval_args, device, generative_model,
                     nodes_dist, prop_dist, dataset_info, n_samples=10,
                     batch_size=10, save_to_xyz=False):
    batch_size = min(batch_size, n_samples)
    assert n_samples % batch_size == 0
    molecules = {'one_hot': [], 'x': [], 'node_mask': []}
    start_time = time.time()
    for i in range(int(n_samples/batch_size)):
        nodesxsample = nodes_dist.sample(batch_size)
        one_hot, charges, x, node_mask = sample(
            args, device, generative_model, dataset_info, prop_dist=prop_dist, nodesxsample=nodesxsample)

        molecules['one_hot'].append(one_hot.detach().cpu())
        molecules['x'].append(x.detach().cpu())
        molecules['node_mask'].append(node_mask.detach().cpu())

        current_num_samples = (i+1) * batch_size
        secs_per_sample = (time.time() - start_time) / current_num_samples
        print('\t %d/%d Molecules generated at %.2f secs/sample' % (
            current_num_samples, n_samples, secs_per_sample))

        if save_to_xyz:
            id_from = i * batch_size
            qm9_visualizer.save_xyz_file(
                join(eval_args.output_path, 'analyzed_molecules/'),
                one_hot, charges, x, dataset_info, id_from, name='molecule',
                node_mask=node_mask)

    molecules = {key: torch.cat(molecules[key], dim=0) for key in molecules}
    stability_dict, rdkit_metrics = analyze_stability_for_molecules(
        molecules, dataset_info)

    return stability_dict, rdkit_metrics


def test(args, flow_dp, nodes_dist, device, dtype, loader, partition='Test', num_passes=1):
    flow_dp.eval()
    nll_epoch = 0
    n_samples = 0
    for pass_number in range(num_passes):
        with torch.no_grad():
            for i, data in enumerate(loader):
                # Get data
                x = data['positions'].to(device, dtype)
                node_mask = data['atom_mask'].to(device, dtype).unsqueeze(2)
                edge_mask = data['edge_mask'].to(device, dtype)
                one_hot = data['one_hot'].to(device, dtype)
                charges = (data['charges'] if args.include_charges else torch.zeros(0)).to(device, dtype)

                batch_size = x.size(0)

                x = remove_mean_with_mask(x, node_mask)
                check_mask_correct([x, one_hot], node_mask)
                assert_mean_zero_with_mask(x, node_mask)

                h = {'categorical': one_hot, 'integer': charges}

                if len(args.conditioning) > 0:
                    context = prepare_context(args.conditioning, data).to(device, dtype)
                    assert_correctly_masked(context, node_mask)
                else:
                    context = None

                # transform batch through flow
                if 'repa' in args.model:
                    nll, _, _, _ = losses.compute_loss_and_nll_repa(
                        args, flow_dp, nodes_dist, x, h, 0,
                        node_mask, edge_mask, context)
                else:
                    nll, _, _, _ = losses.compute_loss_and_nll(args, flow_dp, nodes_dist, x, h, node_mask,
                                                        edge_mask, context)
                # standard nll from forward KL

                nll_epoch += nll.item() * batch_size
                n_samples += batch_size
                if i % args.n_report_steps == 0:
                    print(f"\r {partition} NLL \t, iter: {i}/{len(loader)}, "
                          f"NLL: {nll_epoch/n_samples:.2f}")

    return nll_epoch/n_samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default="outputs/edm_1",
                        help='Specify model path')
    parser.add_argument('--n_samples', type=int, default=100,
                        help='Specify model path')
    parser.add_argument('--batch_size_gen', type=int, default=100,
                        help='Specify model path')
    parser.add_argument('--cuda_id', type=int, default=0,
                        help='CUDA Device ID')
    parser.add_argument('--random_seed', nargs='*', default=None,
                        help='Random seed list for generation, e.g. 42 43 or [42,43].')
    parser.add_argument('--save_to_xyz', type=eval, default=False,
                        help='Should save samples to xyz files.')
    parser.add_argument('--load_epoch', type=int, default=None,
                        help='Load checkpoint at specific epoch (e.g. 100). '
                             'If not set, load default args.pickle and generative_model[_ema].npy')

    eval_args, unparsed_args = parser.parse_known_args()

    assert eval_args.model_path is not None
    eval_args.random_seed = parse_random_seed_list(eval_args.random_seed)

    if eval_args.load_epoch is not None:
        args_fn = f'args_{eval_args.load_epoch}.pickle'
    else:
        args_fn = 'args.pickle'
    with open(join(eval_args.model_path, args_fn), 'rb') as f:
        args = pickle.load(f)

    # Supply defaults for fields absent from older saved arguments.
    if not hasattr(args, 'normalization_factor'):
        args.normalization_factor = 1
    if not hasattr(args, 'aggregation_method'):
        args.aggregation_method = 'sum'

    args.cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device(f"cuda:{eval_args.cuda_id}" if args.cuda else "cpu")
    args.device = device
    dtype = torch.float32
    utils.create_folders(args)
    seed_everything(42)
    print(args)

    # Retrieve QM9 dataloaders
    dataloaders, charge_scale = dataset.retrieve_dataloaders(args)

    dataset_info = get_dataset_info(args.dataset, args.remove_h)

    # Load model
    # For evaluation, we don't need repr_model - set has_precomputed_reprs=True to skip initialization
    generative_model, nodes_dist, prop_dist = get_latent_diffusion(
        args, device, dataset_info, dataloaders['train'], has_precomputed_reprs=True
    )
    if prop_dist is not None:
        property_norms = compute_mean_mad(dataloaders, args.conditioning, args.dataset)
        prop_dist.set_normalizer(property_norms)
    generative_model.to(device)

    if eval_args.load_epoch is not None:
        epoch_suffix = f'_{eval_args.load_epoch}'
    else:
        epoch_suffix = ''
    fn = f'generative_model_ema{epoch_suffix}.npy' if args.ema_decay > 0 else f'generative_model{epoch_suffix}.npy'
    flow_state_dict = torch.load(join(eval_args.model_path, fn), map_location=device)
    generative_model.load_state_dict(flow_state_dict)
    generative_model.eval()

    # In GEOM-Drugs the validation partition is named 'val', not 'valid'.
    if args.dataset == 'geom':
        val_name = 'val'
        num_passes = 1
    else:
        val_name = 'valid'
        num_passes = 2

    # Evaluate negative log-likelihood for the validation and test partitions
    val_nll = test(args, generative_model, nodes_dist, device, dtype,
                   dataloaders[val_name],
                   partition='Val')
    print(f'Final val nll {val_nll}')
    test_nll = test(args, generative_model, nodes_dist, device, dtype,
                    dataloaders['test'],
                    partition='Test', num_passes=num_passes)
    print(f'Final test nll {test_nll}')

    for random_seed in eval_args.random_seed:
        print(f'Generating and analyzing samples with random_seed {random_seed}')
        seed_everything(random_seed)
        eval_args.output_path = resolve_seed_output_path(eval_args.model_path, random_seed)

        # Analyze stability, validity, uniqueness and novelty.
        stability_dict, rdkit_metrics = analyze_and_save(
            args, eval_args, device, generative_model, nodes_dist,
            prop_dist, dataset_info, n_samples=eval_args.n_samples,
            batch_size=eval_args.batch_size_gen, save_to_xyz=eval_args.save_to_xyz)
        print(stability_dict)

        fcd_test = compute_fcd_test(rdkit_metrics, dataset_info, args, device)

        if rdkit_metrics is not None:
            rdkit_scores = rdkit_metrics[0]
            print("Validity %.4f, Uniqueness: %.4f, Novelty: %.4f" % (
                rdkit_scores[0], rdkit_scores[1], rdkit_scores[2]))
        else:
            rdkit_scores = None
            print("Install rdkit roolkit to obtain Validity, Uniqueness, Novelty")

        outputs = build_eval_outputs(
            val_nll=val_nll,
            test_nll=test_nll,
            fcd_test=fcd_test,
            stability_dict=stability_dict,
            rdkit_scores=rdkit_scores,
        )
        outputs['random_seed'] = random_seed
        write_eval_log_json(eval_args.output_path, outputs)

    print('Finished')



if __name__ == "__main__":
    main()
