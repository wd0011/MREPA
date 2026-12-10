from torch import nn
import torch

from egnn.egnn_new import EGNN, EquivariantBlock, coord2diff
from equivariant_diffusion.repa_utils import (
    ReprAlignLoss,
    repa_build_mlp,
    repa_init_weights,
)


def repa_build_read_out_mlp(hidden_size, act):
    return nn.Sequential(
        nn.Linear(hidden_size, 2 * hidden_size),
        act,
        nn.Linear(2 * hidden_size, hidden_size),
    )


class EquivariantBlockREPA(EquivariantBlock):
    def __init__(self, *args, read_out=False, read_out_pool="mean", **kwargs):
        super().__init__(*args, **kwargs)
        self.read_out = read_out
        self.read_out_pool = read_out_pool
        assert read_out_pool in ["max", "add", "mean"]
        if self.read_out:
            self.node2cls_mlp = repa_build_read_out_mlp(self.hidden_nf, nn.ReLU())
            self.align_node_norm = nn.LayerNorm(self.hidden_nf)
            self.edge2cls_mlp = repa_build_read_out_mlp(self.hidden_nf, nn.ReLU())
            self.align_edge_norm = nn.LayerNorm(self.hidden_nf)
            self.node2cls_mlp.apply(repa_init_weights)
            self.edge2cls_mlp.apply(repa_init_weights)

    def _pool_batch(self, values, mask, batch_size):
        values = values.view(batch_size, -1, values.size(-1))
        mask = mask.view(batch_size, -1, 1).bool()
        masked_values = values.masked_fill(~mask, 0.0)
        if self.read_out_pool == "add":
            return masked_values.sum(dim=1)
        if self.read_out_pool == "max":
            return values.masked_fill(~mask, torch.finfo(values.dtype).min).max(dim=1).values
        denom = mask.sum(dim=1).clamp_min(1)
        return masked_values.sum(dim=1) / denom

    def forward(self, h, x, edge_index, node_mask=None, edge_mask=None, edge_attr=None, num_node=None):
        distances, coord_diff = coord2diff(x, edge_index, self.norm_constant)
        if self.sin_embedding is not None:
            distances = self.sin_embedding(distances)
        edge_attr = torch.cat([distances, edge_attr], dim=1)
        edge_repr = None
        for i in range(0, self.n_layers):
            h, edge_repr = self._modules["gcl_%d" % i](
                h,
                edge_index,
                edge_attr=edge_attr,
                node_mask=node_mask,
                edge_mask=edge_mask,
            )
        x = self._modules["gcl_equiv"](
            h, x, edge_index, coord_diff, edge_attr, node_mask, edge_mask
        )

        if self.read_out:
            assert edge_repr is not None, f"edge_repr is None; check n_layers={self.n_layers}"
            batch_size = num_node.numel()
            node_pool = self._pool_batch(h, node_mask, batch_size)
            edge_pool = self._pool_batch(edge_repr, edge_mask, batch_size)
            node2cls = self.align_node_norm(self.node2cls_mlp(node_pool))
            edge2cls = self.align_edge_norm(self.edge2cls_mlp(edge_pool))
            cls_token = node2cls + edge2cls
        else:
            cls_token = None

        if node_mask is not None:
            h = h * node_mask
        return h, x, edge_repr, cls_token


class EGNN_REPA(EGNN):
    def __init__(
        self,
        *args,
        alignment_layer=-1,
        projector_dim=512,
        node_z_dim=1536,
        edge_z_dim=512,
        cls_z_dim=1536,
        repa_align_types=None,
        repa_entropy_weight=5e-4,
        repa_use_kl_to_uniform=True,
        repa_layer_weighting="learned",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.alignment_layer = alignment_layer
        if repa_layer_weighting not in {"learned", "uniform"}:
            raise ValueError(f"Unsupported REPA layer weighting: {repa_layer_weighting}")
        if repa_layer_weighting == "uniform" and alignment_layer != -1:
            raise ValueError("uniform REPA layer weighting requires alignment_layer=-1")
        self.repa_layer_weighting = repa_layer_weighting
        self.repa_align_types = set(repa_align_types or ["node", "edge", "cls"])
        self.cls_gen = "cls" in self.repa_align_types and cls_z_dim > 0

        edge_feat_nf = self.sin_embedding.dim * 2 if self.sin_embedding is not None else 2
        for i in range(0, self.n_layers):
            read_out = False
            if self.cls_gen:
                if self.alignment_layer == -1:
                    read_out = True
                elif self.alignment_layer == (i + 1):
                    read_out = True
            self.add_module(
                "e_block_%d" % i,
                EquivariantBlockREPA(
                    self.hidden_nf,
                    edge_feat_nf=edge_feat_nf,
                    device=self.device,
                    act_fn=kwargs.get("act_fn", nn.SiLU()),
                    n_layers=kwargs.get("inv_sublayers", 2),
                    attention=kwargs.get("attention", False),
                    norm_diff=kwargs.get("norm_diff", True),
                    tanh=kwargs.get("tanh", False),
                    coords_range=kwargs.get("coords_range", 15),
                    norm_constant=kwargs.get("norm_constant", 1),
                    sin_embedding=self.sin_embedding,
                    normalization_factor=self.normalization_factor,
                    aggregation_method=self.aggregation_method,
                    read_out=read_out,
                ),
            )

        if self.alignment_layer == 0:
            raise Exception(f"Alignment Layer {self.alignment_layer} is not Supported")
        if self.alignment_layer == -1:
            self.node_align_loss_module = ReprAlignLoss(
                self.n_layers,
                entropy_weight=repa_entropy_weight,
                use_kl_to_uniform=repa_use_kl_to_uniform,
                weighting=repa_layer_weighting,
            )
            self.edge_align_loss_module = ReprAlignLoss(
                self.n_layers,
                entropy_weight=repa_entropy_weight,
                use_kl_to_uniform=repa_use_kl_to_uniform,
                weighting=repa_layer_weighting,
            )
            self.cls_align_loss_module = ReprAlignLoss(
                self.n_layers,
                entropy_weight=repa_entropy_weight,
                use_kl_to_uniform=repa_use_kl_to_uniform,
                weighting=repa_layer_weighting,
            )
            self.node_projectors = nn.ModuleList(
                [
                    repa_build_mlp(self.hidden_nf, projector_dim, node_z_dim)
                    for _ in range(self.n_layers)
                ]
            )
            self.edge_projectors = nn.ModuleList(
                [
                    repa_build_mlp(self.hidden_nf, projector_dim, edge_z_dim)
                    for _ in range(self.n_layers)
                ]
            )
            self.cls_projectors = nn.ModuleList(
                [
                    repa_build_mlp(self.hidden_nf, projector_dim, cls_z_dim)
                    for _ in range(self.n_layers)
                ]
            )
        else:
            self.node_projectors = repa_build_mlp(self.hidden_nf, projector_dim, node_z_dim)
            self.edge_projectors = repa_build_mlp(self.hidden_nf, projector_dim, edge_z_dim)
            self.cls_projectors = repa_build_mlp(self.hidden_nf, projector_dim, cls_z_dim)
        self.node_projectors.apply(repa_init_weights)
        self.edge_projectors.apply(repa_init_weights)
        self.cls_projectors.apply(repa_init_weights)

    def _pool_batch(self, values, mask, batch_size):
        values = values.view(batch_size, -1, values.size(-1))
        mask = mask.view(batch_size, -1, 1).bool()
        masked_values = values.masked_fill(~mask, 0.0)
        denom = mask.sum(dim=1).clamp_min(1)
        return masked_values.sum(dim=1) / denom

    def forward(
        self,
        h,
        x,
        edge_index,
        node_mask=None,
        edge_mask=None,
        num_node=None,
        pretrain_node_mask=None,
        pretrain_pair_mask=None,
        return_analysis=False,
    ):
        distances, _ = coord2diff(x, edge_index)
        if self.sin_embedding is not None:
            distances = self.sin_embedding(distances)

        h = self.embedding(h)
        collect_repa = self.training and (
            pretrain_node_mask is not None or pretrain_pair_mask is not None
        )

        z_tildes = {key: [] for key in self.repa_align_types}
        analysis_states = {}
        for i in range(0, self.n_layers):
            h, x, edge_repr, cls = self._modules["e_block_%d" % i](
                h,
                x,
                edge_index,
                node_mask=node_mask,
                edge_mask=edge_mask,
                edge_attr=distances,
                num_node=num_node,
            )

            if collect_repa and self.alignment_layer == -1:
                if "node" in self.repa_align_types and pretrain_node_mask is not None:
                    z_tildes["node"].append(
                        self.node_projectors[i](h[pretrain_node_mask.flatten()])
                    )
                if "edge" in self.repa_align_types and pretrain_pair_mask is not None:
                    z_tildes["edge"].append(
                        self.edge_projectors[i](edge_repr[pretrain_pair_mask.flatten()])
                    )
                if self.cls_gen:
                    z_tildes["cls"].append(self.cls_projectors[i](cls))
            if collect_repa and (i + 1) == self.alignment_layer:
                if "node" in self.repa_align_types and pretrain_node_mask is not None:
                    z_tildes["node"] = self.node_projectors(h[pretrain_node_mask.flatten()])
                if "edge" in self.repa_align_types and pretrain_pair_mask is not None:
                    z_tildes["edge"] = self.edge_projectors(edge_repr[pretrain_pair_mask.flatten()])
                if self.cls_gen:
                    z_tildes["cls"] = self.cls_projectors(cls)

            if return_analysis:
                layer_state = {}
                layer_state["node_raw"] = (
                    h[pretrain_node_mask.flatten()].detach()
                    if pretrain_node_mask is not None
                    else h.detach()
                )
                layer_state["edge_raw"] = (
                    edge_repr[pretrain_pair_mask.flatten()].detach()
                    if pretrain_pair_mask is not None
                    else edge_repr.detach()
                )
                if num_node is not None:
                    batch_size = int(num_node.numel())
                    node_pool = self._pool_batch(h, node_mask, batch_size)
                    edge_pool = self._pool_batch(edge_repr, edge_mask, batch_size)
                    layer_state["graph_raw"] = (node_pool + edge_pool).detach()
                analysis_states[i + 1] = layer_state

        h = self.embedding_out(h)
        if node_mask is not None:
            h = h * node_mask
        if return_analysis:
            return h, x, z_tildes, analysis_states
        return h, x, z_tildes
