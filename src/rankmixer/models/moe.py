"""Sparse Mixture-of-Experts (SMoE) FFN layers for RankMixer (Section 3.4 & Figure 3)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class DTSISparseMoEFFN(nn.Module):
    """Sparse-MoE Per-Token FFN with ReLU Routing and DTSI-MoE (Section 3.4, Eq. 10-11).

    Combines two complementary paper mechanisms:
      1. **ReLU Routing + Adaptive L1 Penalty**: Replaces Top-k+Softmax with
         ``G_{i,j} = ReLU(h(s_i))_j`` and adaptive ``L_reg`` so high-information tokens
         activate more experts while average sparsity tracks ``target_sparsity``.
      2. **Dense-Training / Sparse-Inference (DTSI-MoE)**: Maintains two per-token routers,
         ``h_train`` (unregularized dense training) and ``h_infer`` (L1-regularized sparse
         inference). Both are updated during training; only ``h_infer`` runs at inference.
    """

    track_custom_flops = True

    def __init__(
        self,
        num_tokens: int,
        d_model: int,
        num_experts: int = 4,
        expert_expansion: float = 1.0,
        target_sparsity: float = 0.5,
        l1_lambda: float = 1e-4,
        l1_adapt_rate: float = 1.005,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.d_model = d_model
        self.num_experts = num_experts
        self.hidden_dim = max(1, int(round(d_model * expert_expansion)))
        self.target_sparsity = target_sparsity
        self.l1_adapt_rate = l1_adapt_rate
        self.dropout = dropout

        init_lambda = 0.0 if target_sparsity >= 1.0 else l1_lambda
        self.register_buffer("l1_lambda", torch.tensor(init_lambda, dtype=torch.float32))

        # Per-token, per-expert fused weights: (T, N_e, D, H_e) and (T, N_e, H_e, D)
        self.w1 = nn.Parameter(torch.empty(num_tokens, num_experts, d_model, self.hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(num_tokens, num_experts, 1, self.hidden_dim))
        self.w2 = nn.Parameter(torch.empty(num_tokens, num_experts, self.hidden_dim, d_model))
        self.b2 = nn.Parameter(torch.zeros(num_tokens, num_experts, 1, d_model))

        for t in range(num_tokens):
            for e in range(num_experts):
                nn.init.kaiming_uniform_(self.w1[t, e], a=math.sqrt(5))
                nn.init.kaiming_uniform_(self.w2[t, e], a=math.sqrt(5))

        # Dual per-token routers: h_train (dense training) and h_infer (sparse inference).
        # Small weight std + positive bias ensures all experts start active (no dead ReLU at step 0).
        self.router_train_w = nn.Parameter(torch.empty(num_tokens, d_model, num_experts))
        self.router_train_b = nn.Parameter(torch.full((num_tokens, 1, num_experts), 1.0))
        self.router_infer_w = nn.Parameter(torch.empty(num_tokens, d_model, num_experts))
        init_infer_b = 1.0 if target_sparsity >= 1.0 else 0.5
        self.router_infer_b = nn.Parameter(torch.full((num_tokens, 1, num_experts), init_infer_b))

        nn.init.normal_(self.router_train_w, mean=0.0, std=0.02)
        nn.init.normal_(self.router_infer_w, mean=0.0, std=0.02)

        self.last_forward_flops = 0
        self.last_active_ratio: float = 1.0
        self.last_token_active_ratios: Tensor | None = None

    def _compute_all_experts(self, x_tbd: Tensor) -> Tensor:
        """Execute all ``T * N_e`` expert MLPs in two fused batched GEMM kernels."""
        t, bsz, d = x_tbd.shape
        ne = self.num_experts
        x_exp = x_tbd.unsqueeze(1).expand(t, ne, bsz, d).reshape(t * ne, bsz, d)
        w1_flat = self.w1.view(t * ne, d, self.hidden_dim)
        b1_flat = self.b1.view(t * ne, 1, self.hidden_dim)
        w2_flat = self.w2.view(t * ne, self.hidden_dim, d)
        b2_flat = self.b2.view(t * ne, 1, d)

        h = torch.bmm(x_exp, w1_flat) + b1_flat
        h = F.gelu(h)
        if self.dropout > 0.0:
            h = F.dropout(h, p=self.dropout, training=self.training)
        out = torch.bmm(h, w2_flat) + b2_flat
        return out.view(t, ne, bsz, d).permute(2, 0, 1, 3).contiguous()  # (B, T, N_e, D)

    def forward(
        self, s: Tensor, s_infer: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None, Tensor | None, float, Tensor]:
        bsz, t, d = s.shape
        x_tbd = s.transpose(0, 1).contiguous()

        x_infer_tbd = x_tbd if s_infer is None else s_infer.transpose(0, 1).contiguous()

        logits_infer = (
            torch.bmm(x_infer_tbd, self.router_infer_w) + self.router_infer_b
        ).transpose(0, 1)
        g_infer = F.relu(logits_infer)  # (B, T, N_e)

        active_mask = (g_infer > 0).to(s.dtype)
        token_ratios = active_mask.mean(dim=(0, 2)).detach()
        active_ratio = float(active_mask.mean().item())
        self.last_active_ratio = active_ratio
        self.last_token_active_ratios = token_ratios

        if self.training:
            expert_outs_train = self._compute_all_experts(x_tbd)
            expert_outs_infer = (
                expert_outs_train if s_infer is None else self._compute_all_experts(x_infer_tbd)
            )
            out_infer = torch.einsum("bte,bted->btd", g_infer, expert_outs_infer)

            logits_train = (torch.bmm(x_tbd, self.router_train_w) + self.router_train_b).transpose(
                0, 1
            )
            g_train = F.relu(logits_train)
            out_train = torch.einsum("bte,bted->btd", g_train, expert_outs_train)

            # Adaptive L1 penalty applied solely to h_infer (Eq. 11).
            # When target_sparsity >= 1.0, disable L1 penalty so full activation is preserved.
            reg_loss: Tensor | None = None
            if self.target_sparsity < 1.0:
                lam = float(self.l1_lambda.item())
                reg_loss = lam * g_infer.mean()
                # Gentle dead-ReLU rescue when sparsity drops below target band
                if active_ratio < self.target_sparsity - 0.02:
                    revive = F.relu(0.05 - logits_infer).mean()
                    reg_loss = reg_loss + 1e-3 * revive

                with torch.no_grad():
                    if active_ratio > self.target_sparsity + 0.02:
                        self.l1_lambda.mul_(self.l1_adapt_rate).clamp_(min=1e-5, max=0.02)
                    elif active_ratio < self.target_sparsity - 0.02:
                        self.l1_lambda.div_(self.l1_adapt_rate).clamp_(min=0.0)
                        if self.l1_lambda.item() < 1e-6:
                            self.l1_lambda.zero_()

            self.last_forward_flops = (
                4 * bsz * t * self.num_experts * d * self.hidden_dim
                + 4 * bsz * t * d * self.num_experts
            )
            return out_train, out_infer, reg_loss, active_ratio, token_ratios

        expert_outs_infer = self._compute_all_experts(x_infer_tbd)
        out_infer = torch.einsum("bte,bted->btd", g_infer, expert_outs_infer)
        self.last_forward_flops = int(
            round(
                4 * bsz * t * self.num_experts * d * self.hidden_dim * active_ratio
                + 2 * bsz * t * d * self.num_experts
            )
        )
        return out_infer, None, None, active_ratio, token_ratios


class VanillaSparseMoEFFN(nn.Module):
    """Figure 3 baseline: Vanilla Top-k + Softmax SMoE with optional Switch load-balance loss."""

    track_custom_flops = True

    def __init__(
        self,
        num_tokens: int,
        d_model: int,
        num_experts: int = 4,
        expert_expansion: float = 1.0,
        target_sparsity: float = 0.5,
        use_load_balance: bool = False,
        lb_weight: float = 1e-2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = max(1, min(num_experts, int(round(num_experts * target_sparsity))))
        self.hidden_dim = max(1, int(round(d_model * expert_expansion)))
        self.use_load_balance = use_load_balance
        self.lb_weight = lb_weight
        self.dropout = dropout

        self.w1 = nn.Parameter(torch.empty(num_tokens, num_experts, d_model, self.hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(num_tokens, num_experts, 1, self.hidden_dim))
        self.w2 = nn.Parameter(torch.empty(num_tokens, num_experts, self.hidden_dim, d_model))
        self.b2 = nn.Parameter(torch.zeros(num_tokens, num_experts, 1, d_model))
        for t in range(num_tokens):
            for e in range(num_experts):
                nn.init.kaiming_uniform_(self.w1[t, e], a=math.sqrt(5))
                nn.init.kaiming_uniform_(self.w2[t, e], a=math.sqrt(5))

        self.router_w = nn.Parameter(torch.empty(num_tokens, d_model, num_experts))
        self.router_b = nn.Parameter(torch.zeros(num_tokens, 1, num_experts))
        for t in range(num_tokens):
            nn.init.xavier_uniform_(self.router_w[t])

        self.last_forward_flops = 0
        self.last_active_ratio: float = self.top_k / self.num_experts
        self.last_token_active_ratios: Tensor | None = None

    def forward(self, s: Tensor) -> tuple[Tensor, Tensor | None, Tensor | None, float, Tensor]:
        bsz, t, d = s.shape
        ne = self.num_experts
        x_tbd = s.transpose(0, 1).contiguous()

        logits = (torch.bmm(x_tbd, self.router_w) + self.router_b).transpose(0, 1)
        probs = torch.softmax(logits, dim=-1)

        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_weights = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        gates = torch.zeros_like(probs)
        gates.scatter_(-1, topk_idx, topk_weights)

        x_exp = x_tbd.unsqueeze(1).expand(t, ne, bsz, d).reshape(t * ne, bsz, d)
        h = torch.bmm(x_exp, self.w1.view(t * ne, d, self.hidden_dim)) + self.b1.view(
            t * ne, 1, self.hidden_dim
        )
        h = F.gelu(h)
        if self.dropout > 0.0:
            h = F.dropout(h, p=self.dropout, training=self.training)
        expert_outs = (
            (torch.bmm(h, self.w2.view(t * ne, self.hidden_dim, d)) + self.b2.view(t * ne, 1, d))
            .view(t, ne, bsz, d)
            .permute(2, 0, 1, 3)
        )
        out = torch.einsum("bte,bted->btd", gates, expert_outs)

        reg_loss: Tensor | None = None
        if self.training and self.use_load_balance:
            dispatch_frac = (gates > 0).to(probs.dtype).mean(dim=0)
            router_prob = probs.mean(dim=0)
            reg_loss = self.lb_weight * ne * (dispatch_frac * router_prob).sum(dim=-1).mean()

        active_ratio = self.top_k / self.num_experts
        token_ratios = torch.full((t,), active_ratio, device=s.device)
        self.last_active_ratio = active_ratio
        self.last_token_active_ratios = token_ratios
        self.last_forward_flops = int(
            round(4 * bsz * t * self.top_k * d * self.hidden_dim + 2 * bsz * t * d * ne)
        )
        return out, None, reg_loss, active_ratio, token_ratios
