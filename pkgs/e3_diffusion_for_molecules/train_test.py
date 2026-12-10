import wandb
from equivariant_diffusion.utils import assert_mean_zero_with_mask, remove_mean_with_mask,\
    assert_correctly_masked, sample_center_gravity_zero_gaussian_with_mask
import qm9.visualizer as vis
from qm9.analyze import analyze_stability_for_molecules
from qm9.sampling import sample_chain, sample, sample_sweep_conditional
import utils
import qm9.utils as qm9utils
from qm9 import losses
import time
import torch
from tqdm import tqdm
from geom_distributed import is_main, reduce_mean, run_rank_zero


REPA_BATCH_KEYS = (
    'atomic_reprs',
    'edge_reprs',
    'cls_repr',
    'repa_node_mask',
    'repa_edge_mask',
)


def build_repa_batch(data, device, dtype):
    if not all(key in data for key in REPA_BATCH_KEYS):
        return None

    repa_batch = {}
    for key in REPA_BATCH_KEYS:
        if key.endswith('_mask'):
            repa_batch[key] = data[key].to(device=device, non_blocking=True).bool()
        else:
            repa_batch[key] = data[key].to(device=device, dtype=dtype, non_blocking=True)
    return repa_batch


def materialize_log_scalars(logs):
    if not logs:
        return {}
    return {
        key: value.item() if torch.is_tensor(value) else value
        for key, value in logs.items()
    }


def build_train_progress(loader, epoch):
    return tqdm(
        enumerate(loader),
        total=len(loader),
        desc=f"Train epoch {epoch}",
        dynamic_ncols=True,
    )


def train_epoch(args, loader, epoch, model, model_dp, model_ema, ema, device, dtype, property_norms, optim,
                nodes_dist, gradnorm_queue, dataset_info, prop_dist):
    model_dp.train()
    model.train()
    nll_epoch = torch.zeros((), device=device)
    nll_epoch_count = 0
    n_report_steps = max(1, args.n_report_steps)
    progress = build_train_progress(loader, epoch) if is_main(args) else enumerate(loader)
    for i, data in progress:
        should_report = is_main(args) and i % n_report_steps == 0
        x = data['positions'].to(device=device, dtype=dtype, non_blocking=True)
        node_mask = data['atom_mask'].to(device=device, dtype=dtype, non_blocking=True).unsqueeze(2)
        edge_mask = data['edge_mask'].to(device=device, dtype=dtype, non_blocking=True)
        one_hot = data['one_hot'].to(device=device, dtype=dtype, non_blocking=True)
        charges = (data['charges'] if args.include_charges else torch.zeros(0)).to(
            device=device, dtype=dtype, non_blocking=True)

        x = remove_mean_with_mask(x, node_mask)

        if args.augment_noise > 0:
            # Add noise eps ~ N(0, augment_noise) around points.
            eps = sample_center_gravity_zero_gaussian_with_mask(x.size(), x.device, node_mask)
            x = x + eps * args.augment_noise

        x = remove_mean_with_mask(x, node_mask)
        if args.data_augmentation:
            x = utils.random_rotation(x).detach()

        check_mask_correct([x, one_hot, charges], node_mask)
        assert_mean_zero_with_mask(x, node_mask)

        h = {'categorical': one_hot, 'integer': charges}

        if len(args.conditioning) > 0:
            context = qm9utils.prepare_context(args.conditioning, data, property_norms).to(
                device=device, dtype=dtype, non_blocking=True)
            assert_correctly_masked(context, node_mask)
        else:
            context = None

        optim.zero_grad()
        repa_batch = (
            build_repa_batch(data, device, dtype)
            if args.model == 'egnn_repa_dynamics'
            else None
        )

        # transform batch through flow
        nll, reg_term, mean_abs_z = losses.compute_loss_and_nll(args, model_dp, nodes_dist,
                                                                x, h, node_mask, edge_mask, context,
                                                                repa_batch=repa_batch,
                                                                current_epoch=epoch)
        # standard nll from forward KL
        loss = nll + args.ode_regularization * reg_term
        loss.backward()

        if args.clip_grad:
            grad_norm = utils.gradient_clipping(model, gradnorm_queue)
        else:
            grad_norm = 0.

        optim.step()

        # Update EMA if enabled.
        if args.ema_decay > 0:
            ema.update_model_average(model_ema, model)

        nll_epoch = nll_epoch + nll.detach() * x.size(0)
        nll_epoch_count += x.size(0)

        if should_report:
            repa_logs = getattr(model, 'latest_repa_logs', None)
            if repa_logs is None and hasattr(model_dp, 'module'):
                repa_logs = getattr(model_dp.module, 'latest_repa_logs', None)
            repa_logs = materialize_log_scalars(repa_logs)

            loss_value = loss.item()
            nll_value = nll.item()
            reg_term_value = reg_term.item()
            postfix = {
                "loss": f"{loss_value:.2f}",
                "nll": f"{nll_value:.2f}",
                "reg": f"{reg_term_value:.1f}",
                "grad": f"{grad_norm:.1f}",
            }
            if repa_logs:
                postfix.update({
                    "repa": f"{repa_logs['REPA alignment loss']:.2f}",
                    "node": f"{repa_logs['REPA node alignment loss']:.2f}",
                    "edge": f"{repa_logs['REPA edge alignment loss']:.2f}",
                    "cls": f"{repa_logs['REPA cls alignment loss']:.2f}",
                })
            progress.set_postfix(postfix)
            batch_log = {"Batch NLL": nll_value}
            if repa_logs:
                batch_log.update(repa_logs)
            wandb.log(batch_log, commit=True)

        if ((epoch % args.test_epochs == 0) and (i % args.visualize_every_batch == 0)
                and not (epoch == 0 and i == 0) and not args.break_train_epoch
                and getattr(args, 'max_train_batches', None) is None):
            def visualize():
                start = time.time()
                if len(args.conditioning) > 0:
                    save_and_sample_conditional(args, device, model_ema, prop_dist, dataset_info, epoch=epoch)
                save_and_sample_chain(model_ema, args, device, dataset_info, prop_dist, epoch=epoch,
                                      batch_id=str(i))
                sample_different_sizes_and_save(model_ema, nodes_dist, args, device, dataset_info,
                                                prop_dist, epoch=epoch)
                tqdm.write(f'Sampling took {time.time() - start:.2f} seconds')

                vis.visualize(f"outputs/{args.exp_name}/epoch_{epoch}_{i}", dataset_info=dataset_info, wandb=wandb)
                vis.visualize_chain(f"outputs/{args.exp_name}/epoch_{epoch}_{i}/chain/", dataset_info, wandb=wandb)
                if len(args.conditioning) > 0:
                    vis.visualize_chain("outputs/%s/epoch_%d/conditional/" % (args.exp_name, epoch), dataset_info,
                                        wandb=wandb, mode='conditional')
            run_rank_zero(args, visualize)
        if args.break_train_epoch or (getattr(args, 'max_train_batches', None) is not None
                                      and i + 1 >= args.max_train_batches):
            break
    train_epoch_nll = reduce_mean(nll_epoch, nll_epoch_count, device, getattr(args, 'ddp', False))
    if is_main(args):
        wandb.log({"Train Epoch NLL": train_epoch_nll}, commit=False)
    return train_epoch_nll


def check_mask_correct(variables, node_mask):
    for i, variable in enumerate(variables):
        if len(variable) > 0:
            assert_correctly_masked(variable, node_mask)


def test(args, loader, epoch, eval_model, device, dtype, property_norms, nodes_dist, partition='Test'):
    eval_model.eval()
    with torch.inference_mode():
        nll_epoch = 0
        n_samples = 0

        n_iterations = len(loader)

        for i, data in enumerate(loader):
            x = data['positions'].to(device=device, dtype=dtype, non_blocking=True)
            batch_size = x.size(0)
            node_mask = data['atom_mask'].to(device=device, dtype=dtype, non_blocking=True).unsqueeze(2)
            edge_mask = data['edge_mask'].to(device=device, dtype=dtype, non_blocking=True)
            one_hot = data['one_hot'].to(device=device, dtype=dtype, non_blocking=True)
            charges = (data['charges'] if args.include_charges else torch.zeros(0)).to(
                device=device, dtype=dtype, non_blocking=True)

            if args.augment_noise > 0:
                # Add noise eps ~ N(0, augment_noise) around points.
                eps = sample_center_gravity_zero_gaussian_with_mask(x.size(),
                                                                    x.device,
                                                                    node_mask)
                x = x + eps * args.augment_noise

            x = remove_mean_with_mask(x, node_mask)
            check_mask_correct([x, one_hot, charges], node_mask)
            assert_mean_zero_with_mask(x, node_mask)

            h = {'categorical': one_hot, 'integer': charges}

            if len(args.conditioning) > 0:
                context = qm9utils.prepare_context(args.conditioning, data, property_norms).to(
                    device=device, dtype=dtype, non_blocking=True)
                assert_correctly_masked(context, node_mask)
            else:
                context = None

            # transform batch through flow
            nll, _, _ = losses.compute_loss_and_nll(args, eval_model, nodes_dist, x, h,
                                                    node_mask, edge_mask, context)
            # standard nll from forward KL

            nll_epoch += nll.item() * batch_size
            n_samples += batch_size
            if is_main(args) and i % args.n_report_steps == 0:
                print(f"\r {partition} NLL \t epoch: {epoch}, iter: {i}/{n_iterations}, "
                      f"NLL: {nll_epoch/n_samples:.2f}")

    return reduce_mean(nll_epoch, n_samples, device, getattr(args, 'ddp', False))


def save_and_sample_chain(model, args, device, dataset_info, prop_dist,
                          epoch=0, id_from=0, batch_id=''):
    one_hot, charges, x = sample_chain(args=args, device=device, flow=model,
                                       n_tries=1, dataset_info=dataset_info, prop_dist=prop_dist)

    vis.save_xyz_file(f'outputs/{args.exp_name}/epoch_{epoch}_{batch_id}/chain/',
                      one_hot, charges, x, dataset_info, id_from, name='chain')

    return one_hot, charges, x


def sample_different_sizes_and_save(model, nodes_dist, args, device, dataset_info, prop_dist,
                                    n_samples=5, epoch=0, batch_size=100, batch_id=''):
    batch_size = min(batch_size, n_samples)
    for counter in range(int(n_samples/batch_size)):
        nodesxsample = nodes_dist.sample(batch_size)
        one_hot, charges, x, node_mask = sample(args, device, model, prop_dist=prop_dist,
                                                nodesxsample=nodesxsample,
                                                dataset_info=dataset_info)
        print(f"Generated molecule: Positions {x[:-1, :, :]}")
        vis.save_xyz_file(f'outputs/{args.exp_name}/epoch_{epoch}_{batch_id}/', one_hot, charges, x, dataset_info,
                          batch_size * counter, name='molecule')


def analyze_and_save(epoch, model_sample, nodes_dist, args, device, dataset_info, prop_dist,
                     n_samples=1000, batch_size=100):
    print(f'Analyzing molecule stability at epoch {epoch}...')
    batch_size = min(batch_size, n_samples)
    assert n_samples % batch_size == 0
    molecules = {'one_hot': [], 'x': [], 'node_mask': []}
    for i in range(int(n_samples/batch_size)):
        nodesxsample = nodes_dist.sample(batch_size)
        one_hot, charges, x, node_mask = sample(args, device, model_sample, dataset_info, prop_dist,
                                                nodesxsample=nodesxsample)

        molecules['one_hot'].append(one_hot.detach().cpu())
        molecules['x'].append(x.detach().cpu())
        molecules['node_mask'].append(node_mask.detach().cpu())

    molecules = {key: torch.cat(molecules[key], dim=0) for key in molecules}
    validity_dict, rdkit_tuple = analyze_stability_for_molecules(
        molecules, dataset_info, datadir=args.datadir)

    wandb.log(validity_dict)
    if rdkit_tuple is not None:
        wandb.log({'Validity': rdkit_tuple[0][0], 'Uniqueness': rdkit_tuple[0][1], 'Novelty': rdkit_tuple[0][2]})
    return validity_dict


def save_and_sample_conditional(args, device, model, prop_dist, dataset_info, epoch=0, id_from=0):
    one_hot, charges, x, node_mask = sample_sweep_conditional(args, device, model, dataset_info, prop_dist)

    vis.save_xyz_file(
        'outputs/%s/epoch_%d/conditional/' % (args.exp_name, epoch), one_hot, charges, x, dataset_info,
        id_from, name='conditional', node_mask=node_mask)

    return one_hot, charges, x
