import math
from typing import Optional

from torch import nn
import torch.nn.functional as F
import torch
from torch_geometric.nn.glob import global_add_pool, global_mean_pool, global_max_pool

from equivariant_diffusion.utils import num2batch

def build_mlp(hidden_size, projector_dim, z_dim):
    return nn.Sequential(
                nn.Linear(hidden_size, projector_dim),
                nn.SiLU(),
                nn.Linear(projector_dim, projector_dim),
                nn.SiLU(),
                nn.Linear(projector_dim, z_dim),
            )

def build_read_out_mlp(hidden_size, act):
    return nn.Sequential(nn.Linear(hidden_size, 2 * hidden_size), act, nn.Linear(2 * hidden_size, hidden_size))

def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
        nn.init.zeros_(m.bias)


def resolve_repa_align_types(repa_align_types, cls_z_dim):
    valid_types = {'node', 'edge', 'cls'}
    if repa_align_types is None:
        align_types = {'node', 'edge', 'cls'}
    else:
        align_types = set(repa_align_types)
    invalid_types = align_types - valid_types
    if invalid_types:
        raise ValueError(f'Unsupported REPA align types: {sorted(invalid_types)}')
    return align_types


class ReprAlignLoss(nn.Module):
    def __init__(
        self,
        n_layers: int,
        tau: float = 2.0,
        dropout_p: float = 0.1,
        eps_floor: float = 0.02,       # ε-floor
        warmup_ratio: float = 0.20,    # 前 20% epoch 冻结 gate
        min_tau: float = 1.0,          # 退火下限
        entropy_weight: float = 0.0,   # α 熵正则系数（>0 表示鼓励更均匀）
        use_kl_to_uniform: bool = True, # True: 用 KL(α||均匀)；False: 用 −H(α)
        weighting: str = "learned",
    ):
        super().__init__()
        if weighting not in {"learned", "uniform"}:
            raise ValueError(f"Unsupported REPA layer weighting: {weighting}")
        self.weighting = weighting
        self.init_tau = tau
        self.min_tau = min_tau
        self.dropout_p = dropout_p
        self.eps_floor = eps_floor
        self.warmup_ratio = warmup_ratio
        self.entropy_weight = entropy_weight
        self.use_kl_to_uniform = use_kl_to_uniform

        # Keep the checkpoint key and optimizer parameter order in both modes.
        self.raw_weights = nn.Parameter(
            torch.zeros(n_layers), requires_grad=(weighting == "learned")
        )

    def _schedule(self, epoch: Optional[int], total_epochs: Optional[int]):
        """
        返回 (tau, freeze_gate)
        - freeze_gate: 是否冻结 gate（不对 raw_weights 求梯度）
        - tau: 当前温度
        约定 epoch 为 0-index（即 [0, total_epochs-1]）
        """
        if epoch is None or total_epochs is None or total_epochs <= 0:
            return self.init_tau, False

        warmup_epochs = max(0, int(total_epochs * self.warmup_ratio))
        if epoch < warmup_epochs:
            # 冻结阶段：τ 保持初始值，且不更新 gate
            return self.init_tau, True

        # 退火阶段：将 τ 从 init_tau 线性降到 min_tau
        remain = max(1, total_epochs - warmup_epochs)
        t = min(1.0, max(0.0, (epoch - warmup_epochs) / remain))  # [0,1]
        tau = self.init_tau - (self.init_tau - self.min_tau) * t
        tau = max(self.min_tau, tau)
        return tau, False

    def forward(self, layer_losses, epoch: Optional[int] = None, total_epochs: Optional[int] = None):
        assert len(layer_losses) == len(self.raw_weights)
        L = len(self.raw_weights)

        if self.weighting == "uniform":
            # Fixed mean: no learned gate, schedule, dropout or gate regularization.
            losses = torch.stack(layer_losses)
            weights = torch.full_like(losses, 1.0 / L)
            return losses.mean(), weights

        # 温度与冻结
        tau, freeze_gate = self._schedule(epoch, total_epochs)

        # 计算权重
        logits = self.raw_weights
        if self.training and freeze_gate:
            logits = logits.detach()

        weights = F.softmax(logits / tau, dim=0)

        # Dropout -> 归一化
        if self.training and self.dropout_p > 0.0:
            mask = (torch.rand_like(weights) > self.dropout_p).float()
            weights = weights * mask
            s = weights.sum()
            if s <= 1e-12:
                weights = torch.full_like(weights, 1.0 / L)
            else:
                weights = weights / s

        # ε-floor
        if self.eps_floor > 0.0:
            weights = (1.0 - self.eps_floor) * weights + self.eps_floor / L

        # 组合损失
        losses = torch.stack(layer_losses)  # [L]
        total_loss = torch.dot(weights, losses)

        # α 熵正则（鼓励更均匀）
        if self.entropy_weight > 0.0:
            w_safe = weights.clamp_min(1e-12)
            if self.use_kl_to_uniform:
                # KL(α || 均匀) = ∑ α_i log α_i + log L
                kl_u = (w_safe * w_safe.log()).sum() + math.log(L)
                total_loss = total_loss + self.entropy_weight * kl_u
            else:
                # 最大化熵：loss -= λ * H(α) ；H(α) = −∑ α_i log α_i
                entropy = -(w_safe * w_safe.log()).sum()
                total_loss = total_loss - self.entropy_weight * entropy
        return total_loss, weights


class GCL(nn.Module):
    def __init__(self, input_nf, output_nf, hidden_nf, normalization_factor, aggregation_method,
                 edges_in_d=0, nodes_att_dim=0, act_fn=nn.SiLU(), attention=False):
        super(GCL, self).__init__()
        input_edge = input_nf * 2
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method
        self.attention = attention

        self.edge_mlp = nn.Sequential(
            nn.Linear(input_edge + edges_in_d, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
            act_fn)

        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_nf + input_nf + nodes_att_dim, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, output_nf))

        if self.attention:
            self.att_mlp = nn.Sequential(
                nn.Linear(hidden_nf, 1),
                nn.Sigmoid())

    def edge_model(self, source, target, edge_attr, edge_mask):
        if edge_attr is None:  # Unused.
            out = torch.cat([source, target], dim=1)
        else:
            out = torch.cat([source, target, edge_attr], dim=1)
        mij = self.edge_mlp(out)

        if self.attention:
            att_val = self.att_mlp(mij)
            out = mij * att_val
        else:
            out = mij

        if edge_mask is not None:
            out = out * edge_mask
        return out, mij

    def node_model(self, x, edge_index, edge_attr, node_attr):
        row, col = edge_index
        agg = unsorted_segment_sum(edge_attr, row, num_segments=x.size(0),
                                   normalization_factor=self.normalization_factor,
                                   aggregation_method=self.aggregation_method) # 把边信息传递到node上
        if node_attr is not None:
            agg = torch.cat([x, agg, node_attr], dim=1)
        else:
            agg = torch.cat([x, agg], dim=1)
        out = x + self.node_mlp(agg)
        return out, agg

    def forward(self, h, edge_index, edge_attr=None, node_attr=None, node_mask=None, edge_mask=None):
        row, col = edge_index
        edge_feat, mij = self.edge_model(h[row], h[col], edge_attr, edge_mask)
        h, agg = self.node_model(h, edge_index, edge_feat, node_attr)
        if node_mask is not None:
            h = h * node_mask
        return h, mij # 这里的mij是所有节点的matrix的edge表征。edge_feat的话是基于edge_mask mask过的edge表征。选择合适的edge表征。


class EquivariantUpdate(nn.Module):
    def __init__(self, hidden_nf, normalization_factor, aggregation_method,
                 edges_in_d=1, act_fn=nn.SiLU(), tanh=False, coords_range=10.0):
        super(EquivariantUpdate, self).__init__()
        self.tanh = tanh
        self.coords_range = coords_range
        input_edge = hidden_nf * 2 + edges_in_d
        layer = nn.Linear(hidden_nf, 1, bias=False)
        torch.nn.init.xavier_uniform_(layer.weight, gain=0.001)
        self.coord_mlp = nn.Sequential(
            nn.Linear(input_edge, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
            act_fn,
            layer)
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method

    def coord_model(self, h, coord, edge_index, coord_diff, edge_attr, edge_mask):
        row, col = edge_index
        input_tensor = torch.cat([h[row], h[col], edge_attr], dim=1)
        if self.tanh:
            trans = coord_diff * torch.tanh(self.coord_mlp(input_tensor)) * self.coords_range
        else:
            trans = coord_diff * self.coord_mlp(input_tensor)
        if edge_mask is not None:
            trans = trans * edge_mask
        agg = unsorted_segment_sum(trans, row, num_segments=coord.size(0),
                                   normalization_factor=self.normalization_factor,
                                   aggregation_method=self.aggregation_method)
        coord = coord + agg
        return coord

    def forward(self, h, coord, edge_index, coord_diff, edge_attr=None, node_mask=None, edge_mask=None):
        coord = self.coord_model(h, coord, edge_index, coord_diff, edge_attr, edge_mask)
        if node_mask is not None:
            coord = coord * node_mask
        return coord


class EquivariantBlockWithReadOut(nn.Module):
    def __init__(self, hidden_nf, edge_feat_nf=2, device='cpu', act_fn=nn.SiLU(), n_layers=2, attention=True,
                 norm_diff=True, tanh=False, coords_range=15, norm_constant=1, sin_embedding=None,
                 normalization_factor=100, aggregation_method='sum', read_out=False, read_out_pool='mean'):
        super(EquivariantBlockWithReadOut, self).__init__()
        self.hidden_nf = hidden_nf
        self.device = device
        self.n_layers = n_layers
        self.coords_range_layer = float(coords_range)
        self.norm_diff = norm_diff
        self.norm_constant = norm_constant
        self.sin_embedding = sin_embedding
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method
        self.read_out = read_out
        assert read_out_pool in ['max', 'add', 'mean']

        for i in range(0, n_layers):
            self.add_module("gcl_%d" % i, GCL(self.hidden_nf, self.hidden_nf, self.hidden_nf, edges_in_d=edge_feat_nf,
                                              act_fn=act_fn, attention=attention,
                                              normalization_factor=self.normalization_factor,
                                              aggregation_method=self.aggregation_method))
        self.add_module("gcl_equiv", EquivariantUpdate(hidden_nf, edges_in_d=edge_feat_nf, act_fn=nn.SiLU(), tanh=tanh,
                                                       coords_range=self.coords_range_layer,
                                                       normalization_factor=self.normalization_factor,
                                                       aggregation_method=self.aggregation_method))
        if self.read_out:
            self.global_pool = eval("global_" + read_out_pool + "_pool")
            self.node2cls_mlp = build_read_out_mlp(self.hidden_nf, nn.ReLU())
            self.align_node_norm = nn.LayerNorm(self.hidden_nf)
            self.edge2cls_mlp = build_read_out_mlp(self.hidden_nf, nn.ReLU())
            self.align_edge_norm = nn.LayerNorm(self.hidden_nf)
            self.node2cls_mlp.apply(init_weights)
            self.edge2cls_mlp.apply(init_weights)
        self.to(self.device)

    def forward(self, h, x, edge_index, node_mask=None, edge_mask=None, edge_attr=None, num_node=None):
        # Edit Emiel: Remove velocity as input
        distances, coord_diff = coord2diff(x, edge_index, self.norm_constant)
        if self.sin_embedding is not None:
            distances = self.sin_embedding(distances)
        edge_attr = torch.cat([distances, edge_attr], dim=1)
        for i in range(0, self.n_layers):
            h, e = self._modules["gcl_%d" % i](h, edge_index, edge_attr=edge_attr, node_mask=node_mask, edge_mask=edge_mask)
        # _ 是edge 的matrix 表征。
        x = self._modules["gcl_equiv"](h, x, edge_index, coord_diff, edge_attr, node_mask, edge_mask) # 通过节点和边更新coord信息
        # Important, the bias of the last linear might be non-zero
        if self.read_out:
            node_idx = num2batch(num_node)
            edge_idx = num2batch(num_node ** 2 - num_node) # (pair matrix - diagonal)
            node2cls = self.node2cls_mlp(self.global_pool(h[node_mask.to(torch.bool).flatten()], node_idx))
            node2cls = self.align_node_norm(node2cls)
            edge2cls = self.edge2cls_mlp(self.global_pool(e[edge_mask.to(torch.bool).flatten()], edge_idx))
            edge2cls = self.align_edge_norm(edge2cls)
            cls_token = node2cls + edge2cls
        else:
            cls_token = None
        if node_mask is not None:
            h = h * node_mask
        return h, x, e, cls_token

class EGNN_REPA(nn.Module):
    def __init__(self, in_node_nf, in_edge_nf, hidden_nf, device='cpu', act_fn=nn.SiLU(), n_layers=3, attention=False,
                 norm_diff=True, out_node_nf=None, tanh=False, coords_range=15, norm_constant=1, inv_sublayers=2,
                 sin_embedding=False, normalization_factor=100, aggregation_method='sum', alignment_layer=-1,
                 projector_dim=512, node_z_dim=1536, edge_z_dim=512, cls_z_dim=0, repa_align_types=None,
                 repa_layer_weighting="learned"):
        super(EGNN_REPA, self).__init__()
        if out_node_nf is None:
            out_node_nf = in_node_nf
        self.hidden_nf = hidden_nf
        self.device = device
        self.n_layers = n_layers
        self.coords_range_layer = float(coords_range/n_layers) if n_layers > 0 else float(coords_range)
        self.norm_diff = norm_diff
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method
        self.alignment_layer = alignment_layer
        if repa_layer_weighting not in {"learned", "uniform"}:
            raise ValueError(f"Unsupported REPA layer weighting: {repa_layer_weighting}")
        if repa_layer_weighting == "uniform" and alignment_layer != -1:
            raise ValueError("uniform REPA layer weighting requires alignment_layer=-1")
        self.repa_layer_weighting = repa_layer_weighting
        self.repa_align_types = resolve_repa_align_types(repa_align_types, cls_z_dim)
        self.cls_gen = 'cls' in self.repa_align_types and cls_z_dim != 0

        if sin_embedding:
            self.sin_embedding = SinusoidsEmbeddingNew()
            edge_feat_nf = self.sin_embedding.dim * 2
        else:
            self.sin_embedding = None
            edge_feat_nf = 2

        if self.alignment_layer == 0:
            raise Exception(f"Alignment Layer {self.alignment_layer} is not Supported")
        elif self.alignment_layer == -1:
            self.node_align_loss_module = ReprAlignLoss(self.n_layers, entropy_weight=5e-4, weighting=repa_layer_weighting)
            self.edge_align_loss_module = ReprAlignLoss(self.n_layers, entropy_weight=5e-4, weighting=repa_layer_weighting)
            self.node_projectors = nn.ModuleList(
                [build_mlp(self.hidden_nf, projector_dim, node_z_dim) for _ in
                 range(self.n_layers)])
            self.edge_projectors = nn.ModuleList(
                [build_mlp(self.hidden_nf, projector_dim, edge_z_dim) for _ in
                 range(self.n_layers)])
            self.node_projectors.apply(init_weights)
            self.edge_projectors.apply(init_weights)
            if self.cls_gen:
                self.cls_align_loss_module = ReprAlignLoss(self.n_layers, entropy_weight=5e-4, weighting=repa_layer_weighting)
                self.cls_projectors = nn.ModuleList(
                    [build_mlp(self.hidden_nf, projector_dim, cls_z_dim) for _ in
                     range(self.n_layers)])
                self.cls_projectors.apply(init_weights)
        else:
            self.node_projectors = build_mlp(self.hidden_nf, projector_dim, node_z_dim)
            self.edge_projectors = build_mlp(self.hidden_nf, projector_dim, edge_z_dim)
            self.node_projectors.apply(init_weights)
            self.edge_projectors.apply(init_weights)
            if self.cls_gen:
                self.cls_projectors = build_mlp(self.hidden_nf, projector_dim, cls_z_dim)
                self.cls_projectors.apply(init_weights)

        self.embedding = nn.Linear(in_node_nf, self.hidden_nf)
        self.embedding_out = nn.Linear(self.hidden_nf, out_node_nf)
        for i in range(0, n_layers):
            read_out = False
            if self.cls_gen:
                if self.alignment_layer == -1:
                    read_out = True
                elif self.alignment_layer == (i + 1):
                    read_out = True
                else:
                    pass
            self.add_module("e_block_%d" % i, EquivariantBlockWithReadOut(
                hidden_nf, edge_feat_nf=edge_feat_nf, device=device,
                act_fn=act_fn, n_layers=inv_sublayers,
                attention=attention, norm_diff=norm_diff, tanh=tanh,
                coords_range=coords_range, norm_constant=norm_constant,
                sin_embedding=self.sin_embedding,
                normalization_factor=self.normalization_factor,
                aggregation_method=self.aggregation_method, read_out=read_out))
        self.to(self.device)

    def _pool_batch(self, values, mask, batch_size):
        values = values.view(batch_size, -1, values.size(-1))
        mask = mask.view(batch_size, -1, 1).bool()
        masked_values = values.masked_fill(~mask, 0.0)
        denom = mask.sum(dim=1).clamp_min(1)
        return masked_values.sum(dim=1) / denom

    def forward(self, h, x, edge_index, node_mask=None, edge_mask=None, num_node=None, pretrain_node_mask=None, pretrain_pair_mask=None, return_analysis=False):
        # Edit Emiel: Remove velocity as input
        distances, _ = coord2diff(x, edge_index) # 这里计算所有的距离
        if self.sin_embedding is not None:
            distances = self.sin_embedding(distances)
        h = self.embedding(h)
        z_tildes = {align_type: [] for align_type in self.repa_align_types}
        analysis_states = {}
        for i in range(0, self.n_layers):
            h, x, e, cls = self._modules["e_block_%d" % i](h, x, edge_index, node_mask=node_mask, edge_mask=edge_mask,
                                                           edge_attr=distances, num_node=num_node)
            if self.training:
                if self.alignment_layer == -1:
                    if pretrain_node_mask is not None:
                        if 'node' in z_tildes:
                            z_tildes['node'].append(self.node_projectors[i](h[pretrain_node_mask.flatten(), :]))
                        if 'edge' in z_tildes:
                            z_tildes['edge'].append(self.edge_projectors[i](e[pretrain_pair_mask.flatten(), :]))
                    else:
                        if 'node' in z_tildes:
                            z_tildes['node'].append(self.node_projectors[i](h))
                        if 'edge' in z_tildes:
                            z_tildes['edge'].append(self.edge_projectors[i](e))
                    if self.cls_gen:
                        z_tildes['cls'].append(self.cls_projectors[i](cls))
                if (i + 1) == self.alignment_layer:
                    if pretrain_node_mask is not None:
                        if 'node' in z_tildes:
                            z_tildes['node'] = self.node_projectors(h[pretrain_node_mask.flatten(), :])
                        if 'edge' in z_tildes:
                            z_tildes['edge'] = self.edge_projectors(e[pretrain_pair_mask.flatten(), :])
                    else:
                        if 'node' in z_tildes:
                            z_tildes['node'] = self.node_projectors(h)
                        if 'edge' in z_tildes:
                            z_tildes['edge'] = self.edge_projectors(e)
                    if self.cls_gen:
                        z_tildes['cls'] = self.cls_projectors(cls)
            if return_analysis:
                layer_state = {}
                layer_state['node_raw'] = (
                    h[pretrain_node_mask.flatten(), :].detach()
                    if pretrain_node_mask is not None
                    else h.detach()
                )
                layer_state['edge_raw'] = (
                    e[pretrain_pair_mask.flatten(), :].detach()
                    if pretrain_pair_mask is not None
                    else e.detach()
                )
                if num_node is not None:
                    batch_size = int(num_node.numel())
                    node_pool = self._pool_batch(h, node_mask, batch_size)
                    edge_pool = self._pool_batch(e, edge_mask, batch_size)
                    layer_state['graph_raw'] = (node_pool + edge_pool).detach()
                analysis_states[i + 1] = layer_state

        # Important, the bias of the last linear might be non-zero
        h = self.embedding_out(h)
        if node_mask is not None:
            h = h * node_mask
        # NOTE: z_tildes 的值类型取决于 alignment_layer：
        #   alignment_layer == -1 → dict[str, list[Tensor]] (逐层收集)
        #   alignment_layer  > 0 → dict[str, Tensor]      (单层输出)
        # 调用方 get_align_loss() 通过 isinstance(z_tildes, list) 区分。
        if return_analysis:
            return h, x, z_tildes, analysis_states
        return h, x, z_tildes


class GNN_REPA(nn.Module):
    def __init__(self, in_node_nf, in_edge_nf, hidden_nf, aggregation_method='sum', device='cpu',
                 act_fn=nn.SiLU(), n_layers=4, attention=False,
                 normalization_factor=1, out_node_nf=None, alignment_layer=-1,
                 projector_dim=512, node_z_dim=1536, edge_z_dim=512, cls_z_dim=1536, repa_align_types=None,
                 repa_layer_weighting="learned"):
        super(GNN_REPA, self).__init__()
        if out_node_nf is None:
            out_node_nf = in_node_nf
        self.hidden_nf = hidden_nf
        self.device = device
        self.n_layers = n_layers
        self.alignment_layer = alignment_layer
        if repa_layer_weighting not in {"learned", "uniform"}:
            raise ValueError(f"Unsupported REPA layer weighting: {repa_layer_weighting}")
        if repa_layer_weighting == "uniform" and alignment_layer != -1:
            raise ValueError("uniform REPA layer weighting requires alignment_layer=-1")
        self.repa_layer_weighting = repa_layer_weighting
        self.repa_align_types = resolve_repa_align_types(repa_align_types, cls_z_dim)
        self.cls_gen = 'cls' in self.repa_align_types and cls_z_dim != 0
        if self.cls_gen:
            raise Exception(f'GNN REPA not support cls alignment. Please update GCL for cls readout.')

        if self.alignment_layer == 0:
            raise Exception(f"Alignment Layer {self.alignment_layer} is not Supported")
        elif self.alignment_layer == -1:
            self.node_align_loss_module = ReprAlignLoss(self.n_layers, entropy_weight=5e-4, weighting=repa_layer_weighting)
            self.edge_align_loss_module = ReprAlignLoss(self.n_layers, entropy_weight=5e-4, weighting=repa_layer_weighting)
            self.cls_align_loss_module = ReprAlignLoss(self.n_layers, entropy_weight=5e-4, weighting=repa_layer_weighting)
            self.node_projectors = nn.ModuleList(
                [build_mlp(self.hidden_nf, projector_dim, node_z_dim) for _ in
                 range(self.n_layers)])
            self.edge_projectors = nn.ModuleList(
                [build_mlp(self.hidden_nf, projector_dim, edge_z_dim) for _ in
                 range(self.n_layers)])
            if self.cls_gen:
                self.cls_projectors = nn.ModuleList(
                    [build_mlp(self.hidden_nf, projector_dim, cls_z_dim) for _ in
                     range(self.n_layers)])
        else:
            self.node_projectors = build_mlp(self.hidden_nf, projector_dim, node_z_dim)
            self.edge_projectors = build_mlp(self.hidden_nf, projector_dim, edge_z_dim)
            if self.cls_gen:
                self.cls_projectors = build_mlp(self.hidden_nf, projector_dim, cls_z_dim)

        ### Encoder
        self.embedding = nn.Linear(in_node_nf, self.hidden_nf)
        self.embedding_out = nn.Linear(self.hidden_nf, out_node_nf)
        for i in range(0, n_layers):
            self.add_module("gcl_%d" % i, GCL(
                self.hidden_nf, self.hidden_nf, self.hidden_nf,
                normalization_factor=normalization_factor,
                aggregation_method=aggregation_method,
                edges_in_d=in_edge_nf, act_fn=act_fn,
                attention=attention))
        self.to(self.device)

    def forward(self, h, edges, edge_attr=None, node_mask=None, edge_mask=None, pretrain_node_mask=None, pretrain_pair_mask=None):
        # Edit Emiel: Remove velocity as input
        h = self.embedding(h)
        z_tildes = {align_type: [] for align_type in self.repa_align_types}
        for i in range(0, self.n_layers):
            h, e = self._modules["gcl_%d" % i](h, edges, edge_attr=edge_attr, node_mask=node_mask, edge_mask=edge_mask)
            ## GCL not support cls output now.
            if self.training:
                if self.alignment_layer == -1:
                    if pretrain_node_mask is not None:
                        if 'node' in z_tildes:
                            z_tildes['node'].append(self.node_projectors[i](h[pretrain_node_mask.flatten(), :]))
                        if 'edge' in z_tildes:
                            z_tildes['edge'].append(self.edge_projectors[i](e[pretrain_pair_mask.flatten(), :]))
                    else:
                        if 'node' in z_tildes:
                            z_tildes['node'].append(self.node_projectors[i](h))
                        if 'edge' in z_tildes:
                            z_tildes['edge'].append(self.edge_projectors[i](e))
                    # if self.cls_gen:
                    #     cls_z_tildes.append(self.cls_projectors[i](cls))
                if (i + 1) == self.alignment_layer:
                    if pretrain_node_mask is not None:
                        if 'node' in z_tildes:
                            z_tildes['node'] = self.node_projectors(h[pretrain_node_mask.flatten(), :])
                        if 'edge' in z_tildes:
                            z_tildes['edge'] = self.edge_projectors(e[pretrain_pair_mask.flatten(), :])
                    else:
                        if 'node' in z_tildes:
                            z_tildes['node'] = self.node_projectors(h)
                        if 'edge' in z_tildes:
                            z_tildes['edge'] = self.edge_projectors(e)
                    # if self.cls_gen:
                    #     cls_z_tildes = self.cls_projectors(cls)

        h = self.embedding_out(h)

        # Important, the bias of the last linear might be non-zero
        if node_mask is not None:
            h = h * node_mask
        # NOTE: z_tildes 的值类型取决于 alignment_layer：
        #   alignment_layer == -1 → dict[str, list[Tensor]] (逐层收集)
        #   alignment_layer  > 0 → dict[str, Tensor]      (单层输出)
        # 调用方 get_align_loss() 通过 isinstance(z_tildes, list) 区分。
        return h, z_tildes


class SinusoidsEmbeddingNew(nn.Module):
    def __init__(self, max_res=15., min_res=15. / 2000., div_factor=4):
        super().__init__()
        self.n_frequencies = int(math.log(max_res / min_res, div_factor)) + 1
        self.frequencies = 2 * math.pi * div_factor ** torch.arange(self.n_frequencies)/max_res
        self.dim = len(self.frequencies) * 2

    def forward(self, x):
        x = torch.sqrt(x + 1e-8)
        emb = x * self.frequencies[None, :].to(x.device)
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb.detach()


def coord2diff(x, edge_index, norm_constant=1):
    row, col = edge_index
    coord_diff = x[row] - x[col]
    radial = torch.sum((coord_diff) ** 2, 1).unsqueeze(1)
    norm = torch.sqrt(radial + 1e-8)
    coord_diff = coord_diff/(norm + norm_constant)
    return radial, coord_diff


def unsorted_segment_sum(data, segment_ids, num_segments, normalization_factor, aggregation_method: str):
    """Custom PyTorch op to replicate TensorFlow's `unsorted_segment_sum`.
        Normalization: 'sum' or 'mean'.
    """
    result_shape = (num_segments, data.size(1))
    result = data.new_full(result_shape, 0)  # Init empty result tensor.
    segment_ids = segment_ids.unsqueeze(-1).expand(-1, data.size(1))
    result.scatter_add_(0, segment_ids, data)
    if aggregation_method == 'sum':
        result = result / normalization_factor

    if aggregation_method == 'mean':
        norm = data.new_zeros(result.shape)
        norm.scatter_add_(0, segment_ids, data.new_ones(data.shape))
        norm[norm == 0] = 1
        result = result / norm
    return result
