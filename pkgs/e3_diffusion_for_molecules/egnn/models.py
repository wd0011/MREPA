import torch
import torch.nn as nn
from egnn.egnn_new import EGNN, GNN
from egnn.egnn_repa import EGNN_REPA
from equivariant_diffusion.utils import remove_mean, remove_mean_with_mask
import numpy as np


class EGNN_dynamics_QM9(nn.Module):
    def __init__(self, in_node_nf, context_node_nf,
                 n_dims, hidden_nf=64, device='cpu',
                 act_fn=torch.nn.SiLU(), n_layers=4, attention=False,
                 condition_time=True, tanh=False, mode='egnn_dynamics', norm_constant=0,
                 inv_sublayers=2, sin_embedding=False, normalization_factor=100, aggregation_method='sum',
                 alignment_layer=-1, repa_projector_dim=512, repa_node_z_dim=1536,
                 repa_edge_z_dim=512, repa_cls_z_dim=1536, repa_align_types=None,
                 repa_entropy_weight=5e-4, repa_use_kl_to_uniform=True, max_epochs=3000,
                 repa_layer_weighting="learned"):
        super().__init__()
        self.mode = mode
        if mode in ('egnn_dynamics', 'egnn_repa_dynamics'):
            egnn_cls = EGNN_REPA if mode == 'egnn_repa_dynamics' else EGNN
            egnn_kwargs = {
                'in_node_nf': in_node_nf + context_node_nf,
                'in_edge_nf': 1,
                'hidden_nf': hidden_nf,
                'device': device,
                'act_fn': act_fn,
                'n_layers': n_layers,
                'attention': attention,
                'tanh': tanh,
                'norm_constant': norm_constant,
                'inv_sublayers': inv_sublayers,
                'sin_embedding': sin_embedding,
                'normalization_factor': normalization_factor,
                'aggregation_method': aggregation_method,
            }
            if mode == 'egnn_repa_dynamics':
                egnn_kwargs.update({
                    'alignment_layer': alignment_layer,
                    'projector_dim': repa_projector_dim,
                    'node_z_dim': repa_node_z_dim,
                    'edge_z_dim': repa_edge_z_dim,
                    'cls_z_dim': repa_cls_z_dim,
                    'repa_align_types': repa_align_types,
                    'repa_layer_weighting': repa_layer_weighting,
                    'repa_entropy_weight': repa_entropy_weight,
                    'repa_use_kl_to_uniform': repa_use_kl_to_uniform,
                })
            self.egnn = egnn_cls(**egnn_kwargs)
            self.in_node_nf = in_node_nf
        elif mode == 'gnn_dynamics':
            self.gnn = GNN(
                in_node_nf=in_node_nf + context_node_nf + 3, in_edge_nf=0,
                hidden_nf=hidden_nf, out_node_nf=3 + in_node_nf, device=device,
                act_fn=act_fn, n_layers=n_layers, attention=attention,
                normalization_factor=normalization_factor, aggregation_method=aggregation_method)

        self.context_node_nf = context_node_nf
        self.device = device
        self.n_dims = n_dims
        self.max_epochs = max_epochs
        self._edges_dict = {}
        self.condition_time = condition_time

    def forward(self, t, xh, node_mask, edge_mask, context=None):
        raise NotImplementedError

    def wrap_forward(self, node_mask, edge_mask, context):
        def fwd(time, state):
            return self._forward(time, state, node_mask, edge_mask, context)
        return fwd

    def unwrap_forward(self):
        return self._forward

    def _forward(self, t, xh, node_mask, edge_mask, context,
                 pretrain_node_mask=None, pretrain_pair_mask=None,
                 return_analysis=False):
        bs, n_nodes, dims = xh.shape
        h_dims = dims - self.n_dims
        edges = self.get_adj_matrix(n_nodes, bs, self.device)
        edges = [x.to(self.device) for x in edges]
        num_node = torch.sum(node_mask, dim=1).flatten().to(torch.int64)
        node_mask = node_mask.view(bs*n_nodes, 1)
        edge_mask = edge_mask.view(bs*n_nodes*n_nodes, 1)
        xh = xh.view(bs*n_nodes, -1).clone() * node_mask
        x = xh[:, 0:self.n_dims].clone()
        if h_dims == 0:
            h = torch.ones(bs*n_nodes, 1).to(self.device)
        else:
            h = xh[:, self.n_dims:].clone()

        if self.condition_time:
            if np.prod(t.size()) == 1:
                # t is the same for all elements in batch.
                h_time = torch.empty_like(h[:, 0:1]).fill_(t.item())
            else:
                # t is different over the batch dimension.
                h_time = t.view(bs, 1).repeat(1, n_nodes)
                h_time = h_time.view(bs * n_nodes, 1)
            h = torch.cat([h, h_time], dim=1)

        if context is not None:
            # We're conditioning, awesome!
            context = context.view(bs*n_nodes, self.context_node_nf)
            h = torch.cat([h, context], dim=1)

        z_tildes = None
        analysis_states = None
        if self.mode in ('egnn_dynamics', 'egnn_repa_dynamics'):
            if self.mode == 'egnn_repa_dynamics':
                if return_analysis:
                    h_final, x_final, z_tildes, analysis_states = self.egnn(
                        h, x, edges, node_mask=node_mask, edge_mask=edge_mask,
                        num_node=num_node,
                        pretrain_node_mask=pretrain_node_mask,
                        pretrain_pair_mask=pretrain_pair_mask,
                        return_analysis=True)
                else:
                    h_final, x_final, z_tildes = self.egnn(
                        h, x, edges, node_mask=node_mask, edge_mask=edge_mask,
                        num_node=num_node,
                        pretrain_node_mask=pretrain_node_mask,
                        pretrain_pair_mask=pretrain_pair_mask)
            else:
                if return_analysis:
                    h_final, x_final, analysis_states = self.egnn(
                        h, x, edges, node_mask=node_mask, edge_mask=edge_mask,
                        num_node=num_node,
                        analysis_node_mask=pretrain_node_mask,
                        analysis_edge_mask=pretrain_pair_mask,
                        return_analysis=True)
                else:
                    h_final, x_final = self.egnn(h, x, edges, node_mask=node_mask, edge_mask=edge_mask)
            vel = (x_final - x) * node_mask  # This masking operation is redundant but just in case
        elif self.mode == 'gnn_dynamics':
            xh = torch.cat([x, h], dim=1)
            output = self.gnn(xh, edges, node_mask=node_mask)
            vel = output[:, 0:3] * node_mask
            h_final = output[:, 3:]

        else:
            raise Exception("Wrong mode %s" % self.mode)

        if context is not None:
            # Slice off context size:
            h_final = h_final[:, :-self.context_node_nf]

        if self.condition_time:
            # Slice off last dimension which represented time.
            h_final = h_final[:, :-1]

        vel = vel.view(bs, n_nodes, -1)

        if torch.any(torch.isnan(vel)):
            print('Warning: detected nan, resetting EGNN output to zero.')
            vel = torch.zeros_like(vel)

        if node_mask is None:
            vel = remove_mean(vel)
        else:
            vel = remove_mean_with_mask(vel, node_mask.view(bs, n_nodes, 1))

        if h_dims == 0:
            out = vel
        else:
            h_final = h_final.view(bs, n_nodes, -1)
            out = torch.cat([vel, h_final], dim=2)

        if self.mode == 'egnn_repa_dynamics' and (
            pretrain_node_mask is not None or pretrain_pair_mask is not None
        ):
            if return_analysis:
                return out, z_tildes, analysis_states
            return out, z_tildes
        if return_analysis:
            return out, analysis_states
        return out

    def get_adj_matrix(self, n_nodes, batch_size, device):
        if n_nodes in self._edges_dict:
            edges_dic_b = self._edges_dict[n_nodes]
            if batch_size in edges_dic_b:
                return edges_dic_b[batch_size]
            else:
                # get edges for a single sample
                rows, cols = [], []
                for batch_idx in range(batch_size):
                    for i in range(n_nodes):
                        for j in range(n_nodes):
                            rows.append(i + batch_idx * n_nodes)
                            cols.append(j + batch_idx * n_nodes)
                edges = [torch.LongTensor(rows).to(device),
                         torch.LongTensor(cols).to(device)]
                edges_dic_b[batch_size] = edges
                return edges
        else:
            self._edges_dict[n_nodes] = {}
            return self.get_adj_matrix(n_nodes, batch_size, device)


class EGNN_dynamics_QM9_REPA(EGNN_dynamics_QM9):
    def __init__(self, *args, **kwargs):
        kwargs['mode'] = 'egnn_repa_dynamics'
        super().__init__(*args, **kwargs)
