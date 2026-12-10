import torch
import wandb


def sum_except_batch(x):
    return x.view(x.size(0), -1).sum(dim=-1)


def assert_correctly_masked(variable, node_mask):
    assert (variable * (1 - node_mask)).abs().sum().item() < 1e-8


def compute_loss_and_nll(args, generative_model, nodes_dist, x, h, node_mask, edge_mask, context):
    bs, n_nodes, n_dims = x.size()
    if args.probabilistic_model == 'diffusion':
        edge_mask = edge_mask.view(bs, n_nodes * n_nodes)

        assert_correctly_masked(x, node_mask)

        # Here x is a position tensor, and h is a dictionary with keys
        # 'categorical' and 'integer'.
        loss_dict = generative_model(x, h, node_mask, edge_mask, context)
        # The standalone AE retains the upstream per-molecule tensor contract.
        if torch.is_tensor(loss_dict):
            loss_dict = {'neg_log_pxh': loss_dict}
        nll = loss_dict['neg_log_pxh']
        N = node_mask.squeeze(2).sum(1).long()

        log_pN = nodes_dist.log_prob(N)

        assert nll.size() == log_pN.size()
        nll = nll - log_pN

        # Average over batch.
        nll = nll.mean(0)

        reg_term = torch.tensor([0.]).to(nll.device)
        mean_abs_z = 0.
    else:
        raise ValueError(args.probabilistic_model)

    return nll, reg_term, mean_abs_z, loss_dict


def compute_loss_and_nll_repa(args, generative_model, nodes_dist, x, h, current_epoch, node_mask, edge_mask, context,
                              unimol_data=None,
                              pretrain_node_reprs=None, pretrain_pair_reprs=None, pretrain_cls_reprs=None,
                              pretrain_node_mask=None, pretrain_pair_mask=None):
    bs, n_nodes, n_dims = x.size()
    if args.probabilistic_model == 'diffusion':
        edge_mask = edge_mask.view(bs, n_nodes * n_nodes)

        assert_correctly_masked(x, node_mask)

        # Here x is a position tensor, and h is a dictionary with keys
        # 'categorical' and 'integer'.
        loss_dict = generative_model(x, h, current_epoch, node_mask=node_mask, edge_mask=edge_mask,
                                     context=context, unimol_data=unimol_data,
                                     pretrain_node_reprs=pretrain_node_reprs,
                                     pretrain_pair_reprs=pretrain_pair_reprs, pretrain_cls_reprs=pretrain_cls_reprs,
                                     pretrain_node_mask=pretrain_node_mask, pretrain_pair_mask=pretrain_pair_mask
                                     )
        nll = loss_dict['neg_log_pxh']
        N = node_mask.squeeze(2).sum(1).long()

        log_pN = nodes_dist.log_prob(N)

        assert nll.size() == log_pN.size()

        nll = nll - log_pN

        # Average over batch.
        nll = nll.mean(0)

        nll += loss_dict['alignment_loss']

        reg_term = torch.tensor([0.]).to(nll.device)
        mean_abs_z = torch.tensor(0.).to(nll.device)
    else:
        raise ValueError(args.probabilistic_model)

    return nll, reg_term, mean_abs_z, loss_dict
