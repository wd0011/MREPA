import math
from typing import List, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F


def repa_build_mlp(hidden_size: int, projector_dim: int, z_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(hidden_size, projector_dim),
        nn.SiLU(),
        nn.Linear(projector_dim, projector_dim),
        nn.SiLU(),
        nn.Linear(projector_dim, z_dim),
    )


def repa_init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.xavier_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def repa_similarity_loss(target: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    target = F.normalize(target.detach(), dim=-1)
    pred = F.normalize(pred, dim=-1)
    return 1 - (target * pred).sum(dim=-1).mean()


def repa_zero_loss(device: torch.device, requires_grad: bool) -> torch.Tensor:
    return torch.tensor(0.0, device=device, requires_grad=requires_grad)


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


def repa_align_one_modality(
    target: Optional[torch.Tensor],
    preds,
    align_module: Optional[nn.Module],
    device: torch.device,
    epoch: Optional[int] = None,
    total_epochs: Optional[int] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if target is None or preds is None:
        return repa_zero_loss(device, requires_grad=True), None
    if isinstance(preds, list):
        layer_losses = [repa_similarity_loss(target, pred) for pred in preds]
        return align_module(layer_losses, epoch=epoch, total_epochs=total_epochs)
    return repa_similarity_loss(target, preds), None


class REPAStateManager(nn.Module):
    def __init__(self, align_factor: float = 0.5):
        super().__init__()
        self.align_factor = align_factor
        self.latest_logs = None
        self._batch = None
        self._loss = None
        self._parts = None
        self._current_epoch = None
        self._total_epochs = None

    @property
    def batch(self):
        return self._batch

    def begin(self, repa_batch, current_epoch=None, total_epochs=None):
        self._batch = repa_batch
        self._loss = None
        self._parts = None
        self._current_epoch = current_epoch
        self._total_epochs = total_epochs
        if repa_batch is None:
            self.latest_logs = None

    def end(self):
        self._batch = None
        self._loss = None
        self._parts = None
        self._current_epoch = None
        self._total_epochs = None

    def compute_alignment(self, z_tildes, repa_batch, egnn, device):
        if not self.training or repa_batch is None:
            zero = repa_zero_loss(device, requires_grad=False)
            self._loss = None
            self._parts = None
            return zero, {"node": zero, "edge": zero, "cls": zero}

        node_loss, _ = repa_align_one_modality(
            repa_batch.get("atomic_reprs"),
            z_tildes.get("node"),
            getattr(egnn, "node_align_loss_module", None),
            device,
            epoch=self._current_epoch,
            total_epochs=self._total_epochs,
        )
        edge_loss, _ = repa_align_one_modality(
            repa_batch.get("edge_reprs"),
            z_tildes.get("edge"),
            getattr(egnn, "edge_align_loss_module", None),
            device,
            epoch=self._current_epoch,
            total_epochs=self._total_epochs,
        )
        cls_loss, _ = repa_align_one_modality(
            repa_batch.get("cls_repr"),
            z_tildes.get("cls"),
            getattr(egnn, "cls_align_loss_module", None),
            device,
            epoch=self._current_epoch,
            total_epochs=self._total_epochs,
        )
        total = self.align_factor * (node_loss + edge_loss + cls_loss)
        self.latest_logs = {
            "REPA alignment loss": total.detach(),
            "REPA node alignment loss": node_loss.detach(),
            "REPA edge alignment loss": edge_loss.detach(),
            "REPA cls alignment loss": cls_loss.detach(),
        }
        self._loss = total
        self._parts = {"node": node_loss, "edge": edge_loss, "cls": cls_loss}
        return total, self._parts

    def augment_loss(self, loss, loss_dict):
        if not self.training or self._batch is None:
            return loss, loss_dict

        device = loss.device
        loss_proj = self._loss
        if loss_proj is None:
            loss_proj = repa_zero_loss(device, requires_grad=True)
        loss_proj_parts = self._parts or {
            "node": repa_zero_loss(device, requires_grad=True),
            "edge": repa_zero_loss(device, requires_grad=True),
            "cls": repa_zero_loss(device, requires_grad=True),
        }
        loss = loss + loss_proj
        loss_dict.update(
            {
                "alignment_loss": loss_proj.detach(),
                "node_alignment_loss": loss_proj_parts["node"].detach(),
                "edge_alignment_loss": loss_proj_parts["edge"].detach(),
                "cls_alignment_loss": loss_proj_parts["cls"].detach(),
            }
        )
        return loss, loss_dict
