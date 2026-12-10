from equivariant_diffusion.en_diffusion import EnVariationalDiffusion
from equivariant_diffusion.repa_utils import REPAStateManager


class EnVariationalDiffusionREPA(EnVariationalDiffusion):
    def __init__(self, *args, align_factor=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.repa = REPAStateManager(align_factor)
        self.latest_repa_logs = None

    def phi(self, x, t, node_mask, edge_mask, context):
        repa_batch = self.repa.batch
        if not self.training or repa_batch is None:
            return super().phi(x, t, node_mask, edge_mask, context)

        net_out, z_tildes = self.dynamics._forward(
            t,
            x,
            node_mask,
            edge_mask,
            context,
            pretrain_node_mask=repa_batch.get("repa_node_mask"),
            pretrain_pair_mask=repa_batch.get("repa_edge_mask"),
        )
        self.repa.compute_alignment(
            z_tildes, repa_batch, self.dynamics.egnn, x.device
        )
        return net_out

    def compute_loss(self, x, h, node_mask, edge_mask, context, t0_always):
        loss, loss_dict = super().compute_loss(
            x, h, node_mask, edge_mask, context, t0_always
        )
        return self.repa.augment_loss(loss, loss_dict)

    def forward(
        self, x, h, node_mask=None, edge_mask=None, context=None, repa_batch=None,
        current_epoch=None
    ):
        if self.training and repa_batch is None:
            raise ValueError(
                "Training a REPA model requires repa_batch with precomputed representations."
            )

        self.repa.begin(
            repa_batch,
            current_epoch=current_epoch,
            total_epochs=getattr(self.dynamics, "max_epochs", None),
        )
        try:
            return super().forward(
                x, h, node_mask=node_mask, edge_mask=edge_mask, context=context
            )
        finally:
            self.repa.end()
            self.latest_repa_logs = self.repa.latest_logs
