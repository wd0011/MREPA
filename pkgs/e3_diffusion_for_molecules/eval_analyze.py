# Rdkit import should be first, do not move it
try:
    from rdkit import Chem
except ModuleNotFoundError:
    pass
import utils
import argparse
from qm9 import dataset
from qm9.models import get_model
import os
import json
import random
from equivariant_diffusion.utils import assert_mean_zero_with_mask, remove_mean_with_mask,\
    assert_correctly_masked
import torch
import time
import pickle
import numpy as np
import re
import ast
from configs.datasets_config import get_dataset_info
from os.path import join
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
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def check_mask_correct(variables, node_mask):
    for variable in variables:
        assert_correctly_masked(variable, node_mask)


def resolve_eval_filenames(eval_args):
    if eval_args.load_epoch is not None:
        args_fn = f'args_{eval_args.load_epoch}.pickle'
        epoch_suffix = f'_{eval_args.load_epoch}'
    else:
        args_fn = 'args.pickle'
        epoch_suffix = ''

    if eval_args.ema_decay > 0:
        model_fn = f'generative_model_ema{epoch_suffix}.npy'
    else:
        model_fn = f'generative_model{epoch_suffix}.npy'
    return args_fn, model_fn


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


_EVAL_OPTIONAL_REPA_MISSING_KEY = re.compile(
    r"^dynamics\.egnn\.e_block_\d+\."
    r"(node2cls_mlp|edge2cls_mlp|align_node_norm|align_edge_norm)\."
)


def _is_eval_optional_repa_missing_key(key):
    return _EVAL_OPTIONAL_REPA_MISSING_KEY.match(key) is not None


def load_eval_state_dict(model, state_dict):
    model_keys = set(model.state_dict().keys())
    checkpoint_keys = set(state_dict.keys())
    missing_keys = sorted(model_keys - checkpoint_keys)
    unexpected_keys = sorted(checkpoint_keys - model_keys)
    disallowed_missing = [
        key for key in missing_keys
        if not _is_eval_optional_repa_missing_key(key)
    ]
    if disallowed_missing or unexpected_keys:
        details = []
        if disallowed_missing:
            details.append(f"disallowed missing keys: {disallowed_missing}")
        if unexpected_keys:
            details.append(f"unexpected keys: {unexpected_keys}")
        raise RuntimeError(
            "Checkpoint is incompatible with the evaluation model; "
            + "; ".join(details)
        )

    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys:
        print(
            "Warning: allowing missing eval-only REPA cls readout keys from "
            f"an older checkpoint: {incompatible.missing_keys}"
        )
    return incompatible


def compute_test_smiles(dataset_name, remove_h, args):
    class StaticArgs:
        def __init__(self, dataset, remove_h):
            self.dataset = dataset
            self.batch_size = 1
            self.num_workers = 1
            self.filter_n_atoms = None
            self.datadir = getattr(args, 'datadir', 'qm9/temp')
            self.remove_h = remove_h
            self.include_charges = True
            self.model = getattr(args, 'model', 'egnn_dynamics')
            self.device = getattr(args, 'device', torch.device('cpu'))
            self.sequential = getattr(args, 'sequential', False)
            self.filter_molecule_size = getattr(args, 'filter_molecule_size', None)
            self.debug_dataloader = False
            if dataset.startswith('geom'):
                from geom_data import resolve_geom_data_file
                self.geom_data_file = resolve_geom_data_file(args)
                self.val_proportion = getattr(args, 'val_proportion', .1)
                self.test_proportion = getattr(args, 'test_proportion', .1)
                self.geom_data_manifest = getattr(args, 'geom_data_manifest', None)

    args_dataset = StaticArgs(dataset_name, remove_h)
    dataloaders, charge_scale = dataset.retrieve_dataloaders(args_dataset)
    dataset_info = get_dataset_info(args_dataset.dataset, args_dataset.remove_h)
    if dataset_name.startswith('geom'):
        n_types = len(dataset_info['atom_decoder'])
    else:
        n_types = 4 if remove_h else 5

    mols_smiles = []
    for i, data in enumerate(dataloaders['test']):
        positions = data['positions'][0].view(-1, 3).numpy()
        one_hot = data['one_hot'][0].view(-1, n_types).type(torch.float32)
        atom_type = torch.argmax(one_hot, dim=1).numpy()

        mol = rdkit_functions.build_molecule(
            torch.tensor(positions), torch.tensor(atom_type), dataset_info)
        mol = rdkit_functions.mol2smiles(mol)
        if mol is not None:
            mols_smiles.append(mol)
        if i % 1000 == 0:
            print("\tConverting test dataset to SMILES {0:.2%}".format(
                float(i) / len(dataloaders['test'])))
    return mols_smiles


def get_test_smiles(dataset_info, args):
    dataset_name = dataset_info['name']
    remove_h = not dataset_info['with_h']
    pickle_name = dataset_name + '_test'
    if remove_h:
        pickle_name += '_noH'

    if dataset_name.startswith('geom'):
        from geom_data import geom_reference_cache_key
        pickle_name += '_' + geom_reference_cache_key(args)

    datadir = getattr(args, 'datadir', 'qm9/temp')
    file_name = join(datadir, '%s_smiles.pickle' % pickle_name)

    try:
        with open(file_name, 'rb') as f:
            return pickle.load(f)
    except OSError:
        try:
            os.makedirs(datadir)
        except OSError:
            pass
        qm9_smiles = compute_test_smiles(dataset_name, remove_h=remove_h, args=args)
        with open(file_name, 'wb') as f:
            pickle.dump(qm9_smiles, f)
        return qm9_smiles


def compute_fcd_test(rdkit_metrics, dataset_info, args, device, metric_cls=None):
    if rdkit_metrics is None or rdkit_metrics[-1] is None:
        print('Cannot compute FCD because generated SMILES are unavailable.')
        return None

    if metric_cls is None:
        try:
            from fcd_torch import FCD as metric_cls
        except ModuleNotFoundError:
            print('Install fcd_torch to obtain FCD.')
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


def write_eval_log_json(model_path, outputs):
    os.makedirs(model_path, exist_ok=True)
    with open(join(model_path, 'eval_log.json'), 'w', encoding='utf-8') as f:
        json.dump(outputs, f, ensure_ascii=False, indent=2)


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
        molecules, dataset_info, datadir=getattr(args, 'datadir', 'qm9/temp'))

    return stability_dict, rdkit_metrics


def test(args, flow_dp, nodes_dist, device, dtype, loader, partition='Test', num_passes=1):
    flow_dp.eval()
    nll_epoch = 0
    n_samples = 0
    for pass_number in range(num_passes):
        with torch.inference_mode():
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

                # REPA models are evaluated with model.eval(); precomputed
                # representations are only needed for training-time alignment.
                nll, _, _ = losses.compute_loss_and_nll(args, flow_dp, nodes_dist, x, h, node_mask,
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
                        help='Random seed list for generation, e.g. 42 or [42].')
    parser.add_argument('--save_to_xyz', type=eval, default=False,
                        help='Should save samples to xyz files.')
    parser.add_argument('--load_epoch', type=int, default=None,
                        help='Load checkpoint at specific epoch (e.g. 100). '
                             'If not set, load default args.pickle and generative_model[_ema].npy')
    parser.add_argument('--geom_data_file', default=None,
                        help='Relocated GEOM source; must match the checkpoint data identity.')

    eval_args, unparsed_args = parser.parse_known_args()

    assert eval_args.model_path is not None
    eval_args.random_seed = parse_random_seed_list(eval_args.random_seed)

    args_fn, _ = resolve_eval_filenames(
        argparse.Namespace(load_epoch=eval_args.load_epoch, ema_decay=0))
    with open(join(eval_args.model_path, args_fn), 'rb') as f:
        args = pickle.load(f)

    if args.dataset.startswith('geom') and eval_args.geom_data_file is not None:
        args.geom_data_file = eval_args.geom_data_file

    # Supply defaults for fields absent from older saved arguments.
    if not hasattr(args, 'normalization_factor'):
        args.normalization_factor = 1
    if not hasattr(args, 'aggregation_method'):
        args.aggregation_method = 'sum'
    if not hasattr(args, 'alignment_layer'):
        args.alignment_layer = -1
    if not hasattr(args, 'align_factor'):
        args.align_factor = 0.5
    if not hasattr(args, 'repa_align_types'):
        args.repa_align_types = ['node', 'edge', 'cls']
    if not hasattr(args, 'repa_projector_dim'):
        args.repa_projector_dim = 512
    if not hasattr(args, 'repa_node_z_dim'):
        args.repa_node_z_dim = 1536
    if not hasattr(args, 'repa_edge_z_dim'):
        args.repa_edge_z_dim = 512
    if not hasattr(args, 'repa_cls_z_dim'):
        args.repa_cls_z_dim = 1536
    if not hasattr(args, 'repa_entropy_weight'):
        args.repa_entropy_weight = 5e-4
    if not hasattr(args, 'repa_use_kl_to_uniform'):
        args.repa_use_kl_to_uniform = True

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
    generative_model, nodes_dist, prop_dist = get_model(args, device, dataset_info, dataloaders['train'])
    if prop_dist is not None:
        property_norms = compute_mean_mad(dataloaders, args.conditioning, args.dataset)
        prop_dist.set_normalizer(property_norms)
    generative_model.to(device)

    _, fn = resolve_eval_filenames(
        argparse.Namespace(load_epoch=eval_args.load_epoch, ema_decay=args.ema_decay))
    flow_state_dict = torch.load(join(eval_args.model_path, fn), map_location=device)
    load_eval_state_dict(generative_model, flow_state_dict)
    generative_model.eval()

    # In GEOM-Drugs the validation partition is named 'val', not 'valid'.
    if args.dataset.startswith('geom'):
        val_name = 'val'
        num_passes = 1
    else:
        val_name = 'valid'
        num_passes = 5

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
            if args.dataset.startswith('geom'):
                print("Validity %.4f, Uniqueness: %.4f; GEOM novelty is not evaluated." % (
                    rdkit_scores[0], rdkit_scores[1]))
            else:
                print("Validity %.4f, Uniqueness: %.4f, Novelty: %.4f" % (
                    rdkit_scores[0], rdkit_scores[1], rdkit_scores[2]))
        else:
            rdkit_scores = None
            print("Install rdkit roolkit to obtain Validity, Uniqueness, Novelty")

        print(f'Overview: val nll {val_nll} test nll {test_nll}', stability_dict)
        outputs = build_eval_outputs(
            val_nll=val_nll,
            test_nll=test_nll,
            fcd_test=fcd_test,
            stability_dict=stability_dict,
            rdkit_scores=rdkit_scores,
        )
        outputs['random_seed'] = random_seed
        outputs['n_samples'] = eval_args.n_samples
        if args.dataset.startswith('geom'):
            outputs['geom_data_manifest'] = args.geom_data_manifest
            # The shared metrics implementation has no GEOM training SMILES reference.
            # Its zero placeholder is not a measured novelty value.
            outputs['Novelty_over_uniqueness'] = None
            outputs['novelty_status'] = 'not_evaluated_no_geom_training_smiles_reference'
        write_eval_log_json(eval_args.output_path, outputs)


if __name__ == "__main__":
    main()
