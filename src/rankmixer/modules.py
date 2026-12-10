"""Core RankMixer architecture in pure modern PyTorch.

Implements arXiv:2507.15551v3 (RankMixer: Scaling Up Ranking Models in Industrial Recommenders):
  - Section 3.2: Heterogeneous Feature Encoding + DIN Target Attention + Semantic Tokenization (Eq. 2)
  - Section 3.3.1: Parameter-Free Multi-Head Token Mixing (Eq. 3-5) + Table 3 Routing Ablations
  - Section 3.3.2: Hardware-Aligned Fused Per-Token FFN (Eq. 6-9) via batched GEMM (torch.bmm)
  - Section 3.4: Sparse-MoE with ReLU Routing, Adaptive L1 Regularization, and DTSI-MoE (Eq. 10-11)
  - Figure 3 Baselines: Vanilla Top-k Softmax SMoE & Load-Balanced SMoE
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from rankmixer.config import DatasetMeta, RankMixerConfig


@dataclass(slots=True)
class ModelOutput:
    """Structured forward output supporting multi-task heads and DTSI-MoE auxiliary loss."""

    logits: Tensor                       # (B, num_tasks) primary inference/training logits
    aux_logits: Tensor | None = None     # (B, num_tasks) DTSI h_infer logits during training
    reg_loss: Tensor | None = None       # Scalar sparsity L1 or load-balance regularization loss
    active_ratio: float = 1.0            # Average fraction of active experts (1.0 for dense)
    token_active_ratios: Tensor | None = None  # (L, T) per-layer, per-token active expert ratios


class DINSequenceEncoder(nn.Module):
    """Target-Attention sequence module (Zhou et al., DIN [42]) referenced in Section 3.2."""

    def __init__(self, item_emb_dim: int, rating_emb_dim: int = 8) -> None:
        super().__init__()
        self.rating_emb = nn.Embedding(6, rating_emb_dim, padding_idx=0)  # ratings 1..5, 0=pad
        d_in = item_emb_dim + rating_emb_dim
        self.attn_mlp = nn.Sequential(
            nn.Linear(d_in * 4, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.out_dim = d_in * 2  # concat(target-attended pooling, mean pooling)

    def forward(
        self,
        target_item_emb: Tensor,   # (B, D_i)
        hist_item_embs: Tensor,    # (B, S, D_i)
        hist_ratings: Tensor,      # (B, S)
        hist_len: Tensor,          # (B,)
    ) -> Tensor:
        bsz, seq_len, _ = hist_item_embs.shape
        r_emb = self.rating_emb(hist_ratings)  # (B, S, D_r)
        keys = torch.cat([hist_item_embs, r_emb], dim=-1)  # (B, S, D_in)

        # Pad target with zero rating slot so query & key share identical space
        target_pad = torch.zeros(
            bsz, r_emb.shape[-1], device=target_item_emb.device, dtype=target_item_emb.dtype
        )
        query = torch.cat([target_item_emb, target_pad], dim=-1).unsqueeze(1).expand_as(keys)

        # DIN interaction features: [q, k, q - k, q * k]
        din_feat = torch.cat([query, keys, query - keys, query * keys], dim=-1)
        scores = self.attn_mlp(din_feat).squeeze(-1)  # (B, S)

        pos_idx = torch.arange(seq_len, device=hist_len.device).unsqueeze(0)
        mask = pos_idx < hist_len.unsqueeze(1)  # (B, S)
        has_hist = hist_len > 0  # (B,)

        # Masked softmax for target attention
        masked_scores = scores.masked_fill(~mask, -1e4)
        weights = torch.softmax(masked_scores, dim=-1) * mask.to(scores.dtype)
        attn_pool = torch.bmm(weights.unsqueeze(1), keys).squeeze(1)

        # Masked mean pooling for general long-term user interest
        denom = hist_len.clamp_min(1).to(keys.dtype).unsqueeze(-1)
        mean_pool = (keys * mask.unsqueeze(-1).to(keys.dtype)).sum(dim=1) / denom

        out = torch.cat([attn_pool, mean_pool], dim=-1)
        return out * has_hist.to(out.dtype).unsqueeze(-1)


class SemanticFeatureEncoder(nn.Module):
    """Encodes heterogeneous recommendation features into semantically grouped embeddings.

    Follows Section 3.2:
      e_input = [e_user ; e_item ; e_seq ; e_cross]
    """

    def __init__(self, meta: DatasetMeta, id_dim: int = 32, cat_dim: int = 16, ctx_dim: int = 8) -> None:
        super().__init__()
        # Group 1: User Profile Embeddings
        self.user_emb = nn.Embedding(meta.num_users, id_dim, padding_idx=0)
        self.gender_emb = nn.Embedding(meta.num_genders, ctx_dim)
        self.age_emb = nn.Embedding(meta.num_ages, ctx_dim)
        self.occ_emb = nn.Embedding(meta.num_occupations, cat_dim)
        self.zip_emb = nn.Embedding(meta.num_zips, cat_dim)
        self.user_act_emb = nn.Embedding(meta.num_user_act_buckets, ctx_dim)
        self.user_rat_emb = nn.Embedding(meta.num_user_rating_buckets, ctx_dim)

        # Group 2: Candidate / Item Embeddings
        self.item_emb = nn.Embedding(meta.num_items, id_dim, padding_idx=0)
        self.decade_emb = nn.Embedding(meta.num_decades, ctx_dim)
        self.primary_genre_emb = nn.Embedding(meta.num_genres, cat_dim, padding_idx=0)
        self.multi_genre_emb = nn.Embedding(meta.num_genres, cat_dim, padding_idx=0)
        self.item_pop_emb = nn.Embedding(meta.num_item_pop_buckets, ctx_dim)

        # Group 3: Sequence Module (DIN Target Attention)
        self.seq_encoder = DINSequenceEncoder(item_emb_dim=id_dim, rating_emb_dim=ctx_dim)

        # Group 4: Context & Cross Embeddings
        self.hour_emb = nn.Embedding(meta.num_hours, ctx_dim)
        self.weekday_emb = nn.Embedding(meta.num_weekdays, ctx_dim)
        self.overlap_emb = nn.Embedding(meta.num_overlap_buckets, ctx_dim)
        self.hlen_emb = nn.Embedding(meta.num_hist_len_buckets, ctx_dim)
        self.recency_emb = nn.Embedding(meta.num_recency_buckets, ctx_dim)

        self.field_dims: list[int] = [
            # User (7 fields)
            id_dim, ctx_dim, ctx_dim, cat_dim, cat_dim, ctx_dim, ctx_dim,
            # Item (5 fields)
            id_dim, ctx_dim, cat_dim, cat_dim, ctx_dim,
            # Sequence (1 fused vector)
            self.seq_encoder.out_dim,
            # Context/Cross (5 fields)
            ctx_dim, ctx_dim, ctx_dim, ctx_dim, ctx_dim,
        ]
        self.total_dim = sum(self.field_dims)

        self._init_embeddings()

    def _init_embeddings(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.padding_idx is not None:
                    with torch.no_grad():
                        m.weight[m.padding_idx].zero_()

    def forward_fields(self, batch: dict[str, Tensor]) -> list[Tensor]:
        """Return list of semantically ordered feature embeddings."""
        item_e = self.item_emb(batch["item_id"])
        hist_item_e = self.item_emb(batch["hist_item_ids"])
        seq_e = self.seq_encoder(item_e, hist_item_e, batch["hist_ratings"], batch["hist_len"])

        # Masked mean pooling for multi-hot genres
        mg_ids = batch["item_genres"]  # (B, G)
        mg_e = self.multi_genre_emb(mg_ids)  # (B, G, cat_dim)
        mg_mask = (mg_ids != 0).unsqueeze(-1).to(mg_e.dtype)
        mg_pool = (mg_e * mg_mask).sum(dim=1) / mg_mask.sum(dim=1).clamp_min(1.0)

        return [
            # Semantic Group 1: User Profile
            self.user_emb(batch["user_id"]),
            self.gender_emb(batch["gender"]),
            self.age_emb(batch["age"]),
            self.occ_emb(batch["occupation"]),
            self.zip_emb(batch["zip_prefix"]),
            self.user_act_emb(batch["user_act_bucket"]),
            self.user_rat_emb(batch["user_rating_bucket"]),
            # Semantic Group 2: Candidate / Item
            item_e,
            self.decade_emb(batch["decade"]),
            self.primary_genre_emb(batch["primary_genre"]),
            mg_pool,
            self.item_pop_emb(batch["item_pop_bucket"]),
            # Semantic Group 3: Sequence
            seq_e,
            # Semantic Group 4: Context & Cross
            self.hour_emb(batch["hour"]),
            self.weekday_emb(batch["weekday"]),
            self.overlap_emb(batch["genre_overlap_bucket"]),
            self.hlen_emb(batch["hist_len_bucket"]),
            self.recency_emb(batch["recency_bucket"]),
        ]

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        """Return concatenated embedding vector e_input of shape (B, total_dim)."""
        return torch.cat(self.forward_fields(batch), dim=-1)


class SemanticTokenizer(nn.Module):
    """Semantic-based Feature Tokenization (Section 3.2, Eq. 2).

    Partitions e_input into T equal-width semantic chunks of size d and projects each
    chunk with a dedicated linear projection into D dimensions via a single batched GEMM.
    """

    track_custom_flops = True

    def __init__(self, input_dim: int, num_tokens: int, d_model: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_tokens = num_tokens
        self.d_model = d_model
        self.chunk_dim = math.ceil(input_dim / num_tokens)
        self.padded_dim = self.chunk_dim * num_tokens

        # Per-token projection weights: (T, chunk_dim, d_model)
        self.weight = nn.Parameter(torch.empty(num_tokens, self.chunk_dim, d_model))
        self.bias = nn.Parameter(torch.zeros(num_tokens, 1, d_model))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.last_forward_flops = 0

    def forward(self, e_input: Tensor) -> Tensor:
        bsz = e_input.shape[0]
        if self.padded_dim > self.input_dim:
            e_input = F.pad(e_input, (0, self.padded_dim - self.input_dim))
        # (B, T, chunk_dim) -> (T, B, chunk_dim)
        chunks = e_input.view(bsz, self.num_tokens, self.chunk_dim).transpose(0, 1).contiguous()
        # Fused batched GEMM: (T, B, chunk_dim) @ (T, chunk_dim, D) -> (T, B, D)
        tokens = torch.bmm(chunks, self.weight) + self.bias
        self.last_forward_flops = 2 * bsz * self.num_tokens * self.chunk_dim * self.d_model
        return tokens.transpose(0, 1).contiguous()  # (B, T, D)


class MultiHeadTokenMixing(nn.Module):
    """Parameter-Free Multi-Head Token Mixing (Section 3.3.1, Eq. 3-4).

    Splits each token x_t in R^D into H = T heads of size D/H, then recombines the h-th
    head across all T tokens to form the h-th mixed token s^h in R^D.
    Zero learnable parameters and zero FLOPs — pure memory layout permutation.
    """

    def __init__(self, num_tokens: int, d_model: int) -> None:
        super().__init__()
        assert d_model % num_tokens == 0, "d_model must be divisible by num_tokens (H = T)"
        self.num_tokens = num_tokens
        self.num_heads = num_tokens
        self.head_dim = d_model // num_tokens

    def forward(self, x: Tensor) -> Tensor:
        bsz, t, d = x.shape
        # (B, T, D) -> (B, T, H, D//H) -> (B, H, T, D//H) -> (B, H, T*(D//H)) == (B, T, D)
        return (
            x.view(bsz, t, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
            .view(bsz, self.num_heads, d)
        )


class AllConcatMLPMixing(nn.Module):
    """Table 3 ablation: Concatenates all tokens, applies one large MLP, then splits back."""

    def __init__(self, num_tokens: int, d_model: int) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.d_model = d_model
        total = num_tokens * d_model
        self.proj = nn.Linear(total, total)

    def forward(self, x: Tensor) -> Tensor:
        bsz, t, d = x.shape
        return self.proj(x.reshape(bsz, t * d)).view(bsz, t, d)


class AllShareMixing(nn.Module):
    """Table 3 ablation: Projects the entire concatenated input into a shared vector for all tokens."""

    def __init__(self, num_tokens: int, d_model: int) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.d_model = d_model
        self.proj = nn.Linear(num_tokens * d_model, d_model)

    def forward(self, x: Tensor) -> Tensor:
        bsz, t, d = x.shape
        shared = self.proj(x.reshape(bsz, t * d))  # (B, D)
        return shared.unsqueeze(1).expand(bsz, t, d).contiguous()


class SelfAttentionMixing(nn.Module):
    """Table 3 ablation: Standard Multi-Head Self-Attention using modern PyTorch SDPA."""

    track_custom_flops = True

    def __init__(self, num_tokens: int, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.num_heads = min(num_tokens, 8) if d_model % min(num_tokens, 8) == 0 else 1
        self.head_dim = d_model // self.num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = dropout
        self.last_forward_flops = 0

    def forward(self, x: Tensor) -> Tensor:
        bsz, t, d = x.shape
        qkv = self.qkv(x).view(bsz, t, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        # Attention QK^T and AV FLOPs: 4 * B * H * T * T * Dh = 4 * B * T^2 * D
        self.last_forward_flops = 4 * bsz * t * t * d
        out = out.transpose(1, 2).contiguous().view(bsz, t, d)
        return self.out_proj(out)


class PerTokenFFN(nn.Module):
    """Hardware-Aligned Per-Token FFN (Section 3.3.2, Eq. 6-9).

    Allocates independent parameters (W1_t, b1_t, W2_t, b2_t) per token t in {1..T},
    fused into two single batched GEMM kernels (torch.bmm) for maximum GPU MFU (Section 4.6).
    """

    track_custom_flops = True

    def __init__(self, num_tokens: int, d_model: int, expansion: float = 2.0, dropout: float = 0.1) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.d_model = d_model
        self.hidden_dim = max(1, int(round(d_model * expansion)))
        self.dropout = dropout

        self.w1 = nn.Parameter(torch.empty(num_tokens, d_model, self.hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(num_tokens, 1, self.hidden_dim))
        self.w2 = nn.Parameter(torch.empty(num_tokens, self.hidden_dim, d_model))
        self.b2 = nn.Parameter(torch.zeros(num_tokens, 1, d_model))

        # Per-token Xavier/Kaiming init
        for t in range(num_tokens):
            nn.init.kaiming_uniform_(self.w1[t], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.w2[t], a=math.sqrt(5))

        self.last_forward_flops = 0

    def forward(self, s: Tensor) -> Tensor:
        bsz = s.shape[0]
        # (B, T, D) -> (T, B, D)
        x = s.transpose(0, 1).contiguous()
        h = torch.bmm(x, self.w1) + self.b1
        h = F.gelu(h)
        if self.dropout > 0.0:
            h = F.dropout(h, p=self.dropout, training=self.training)
        out = torch.bmm(h, self.w2) + self.b2
        # Exact Eq. 12: 4 * k * T * D^2 per sample
        self.last_forward_flops = 4 * bsz * self.num_tokens * self.d_model * self.hidden_dim
        return out.transpose(0, 1).contiguous()  # (B, T, D)


class SharedFFN(nn.Module):
    """Table 2 ablation: Standard Transformer FFN with parameters shared across all tokens."""

    def __init__(self, d_model: int, expansion: float = 2.0, dropout: float = 0.1) -> None:
        super().__init__()
        hidden_dim = max(1, int(round(d_model * expansion)))
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, d_model)
        self.dropout = dropout

    def forward(self, s: Tensor) -> Tensor:
        h = F.gelu(self.fc1(s))
        if self.dropout > 0.0:
            h = F.dropout(h, p=self.dropout, training=self.training)
        return self.fc2(h)


class DTSISparseMoEFFN(nn.Module):
    """Sparse-MoE Per-Token FFN with ReLU Routing & DTSI-MoE (Section 3.4, Eq. 10-11).

    Key paper mechanisms:
      1. Per-token non-shared experts: T tokens x N_e experts per token, fused via batched GEMM.
      2. ReLU Routing (Eq. 10): G_{i,j} = ReLU(h(s_i))_j grants flexible expert counts per token.
      3. Adaptive L1 Sparsity Penalty (Eq. 11): L_reg = sum_{i,j} G_{i,j} steered by adaptive lambda
         so the average active-expert ratio converges to target_sparsity s.
      4. Dense-Training / Sparse-Inference (DTSI-MoE): Two routers h_train and h_infer.
         L_reg is applied ONLY to h_infer. During training, experts receive dense gradients
         via h_train while h_infer is jointly trained for sparse inference. At inference,
         only h_infer is used.
    """

    track_custom_flops = True

    def __init__(
        self,
        num_tokens: int,
        d_model: int,
        num_experts: int = 4,
        expert_expansion: float = 0.5,
        target_sparsity: float = 0.5,
        l1_lambda: float = 1e-3,
        l1_adapt_rate: float = 1.05,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.d_model = d_model
        self.num_experts = num_experts
        self.hidden_dim = max(1, int(round(d_model * expert_expansion)))
        self.target_sparsity = target_sparsity
        self.l1_adapt_rate = l1_adapt_rate
        self.dropout = dropout

        # Adaptive lambda stored as buffer so it persists in checkpoints
        self.register_buffer("l1_lambda", torch.tensor(l1_lambda, dtype=torch.float32))

        # Per-token, per-expert fused weights: (T, N_e, D, H_e) and (T, N_e, H_e, D)
        self.w1 = nn.Parameter(torch.empty(num_tokens, num_experts, d_model, self.hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(num_tokens, num_experts, 1, self.hidden_dim))
        self.w2 = nn.Parameter(torch.empty(num_tokens, num_experts, self.hidden_dim, d_model))
        self.b2 = nn.Parameter(torch.zeros(num_tokens, num_experts, 1, d_model))

        for t in range(num_tokens):
            for e in range(num_experts):
                nn.init.kaiming_uniform_(self.w1[t, e], a=math.sqrt(5))
                nn.init.kaiming_uniform_(self.w2[t, e], a=math.sqrt(5))

        # Dual per-token routers: h_train (dense training) and h_infer (sparse inference)
        self.router_train_w = nn.Parameter(torch.empty(num_tokens, d_model, num_experts))
        self.router_train_b = nn.Parameter(torch.full((num_tokens, 1, num_experts), 0.5))
        self.router_infer_w = nn.Parameter(torch.empty(num_tokens, d_model, num_experts))
        self.router_infer_b = nn.Parameter(torch.full((num_tokens, 1, num_experts), 0.25))

        for t in range(num_tokens):
            nn.init.xavier_uniform_(self.router_train_w[t])
            nn.init.xavier_uniform_(self.router_infer_w[t])

        self.last_forward_flops = 0
        self.last_active_ratio: float = 1.0
        self.last_token_active_ratios: Tensor | None = None

    def _compute_all_experts(self, x_tbd: Tensor) -> Tensor:
        """Compute all T * N_e experts in two fused batched GEMMs.

        Args:
            x_tbd: (T, B, D)
        Returns:
            expert_outs: (B, T, N_e, D)
        """
        t, bsz, d = x_tbd.shape
        ne = self.num_experts
        # Expand input across experts: (T, N_e, B, D) -> (T*N_e, B, D)
        x_exp = x_tbd.unsqueeze(1).expand(t, ne, bsz, d).reshape(t * ne, bsz, d)
        w1_flat = self.w1.view(t * ne, d, self.hidden_dim)
        b1_flat = self.b1.view(t * ne, 1, self.hidden_dim)
        w2_flat = self.w2.view(t * ne, self.hidden_dim, d)
        b2_flat = self.b2.view(t * ne, 1, d)

        h = torch.bmm(x_exp, w1_flat) + b1_flat
        h = F.gelu(h)
        if self.dropout > 0.0:
            h = F.dropout(h, p=self.dropout, training=self.training)
        out = torch.bmm(h, w2_flat) + b2_flat  # (T*N_e, B, D)
        return out.view(t, ne, bsz, d).permute(2, 0, 1, 3).contiguous()  # (B, T, N_e, D)

    def forward(
        self, s: Tensor
    ) -> tuple[Tensor, Tensor | None, Tensor | None, float, Tensor]:
        """Returns (main_out, infer_out_for_train, reg_loss, active_ratio, token_active_ratios)."""
        bsz, t, d = s.shape
        x_tbd = s.transpose(0, 1).contiguous()  # (T, B, D)

        # Inference router gates: G_infer = ReLU(h_infer(s))
        logits_infer = (torch.bmm(x_tbd, self.router_infer_w) + self.router_infer_b).transpose(0, 1)
        g_infer = F.relu(logits_infer)  # (B, T, N_e)

        active_mask = (g_infer > 0).to(s.dtype)
        token_ratios = active_mask.mean(dim=(0, 2)).detach()  # (T,)
        active_ratio = float(active_mask.mean().item())
        self.last_active_ratio = active_ratio
        self.last_token_active_ratios = token_ratios

        # Compute experts (fused batched GEMM)
        expert_outs = self._compute_all_experts(x_tbd)  # (B, T, N_e, D)

        # Sparse inference output: sum_j G_{i,j} e_{i,j}(s_i)
        out_infer = torch.einsum("bte,bted->btd", g_infer, expert_outs)

        if self.training:
            # Dense training router gates: G_train = ReLU(h_train(s)) (no L1 penalty!)
            logits_train = (torch.bmm(x_tbd, self.router_train_w) + self.router_train_b).transpose(0, 1)
            g_train = F.relu(logits_train)
            out_train = torch.einsum("bte,bted->btd", g_train, expert_outs)

            # Eq. 11: L_reg normalized by (T * N_e) so lambda is invariant to scaling axes
            l1_term = g_infer.mean()
            reg_loss = float(self.l1_lambda.item()) * l1_term

            # Adaptive lambda update (ReMoE [35]) to steer active_ratio -> target_sparsity
            with torch.no_grad():
                if active_ratio > self.target_sparsity + 0.02:
                    self.l1_lambda.mul_(self.l1_adapt_rate).clamp_(max=0.05)
                elif active_ratio < self.target_sparsity - 0.02:
                    self.l1_lambda.div_(self.l1_adapt_rate).clamp_(min=1e-6)

            # Training FLOPs (dense training)
            self.last_forward_flops = (
                4 * bsz * t * self.num_experts * d * self.hidden_dim
                + 4 * bsz * t * d * self.num_experts
            )
            return out_train, out_infer, reg_loss, active_ratio, token_ratios

        # Inference effective FLOPs scaled by actual sparsity ratio (Section 3.5)
        self.last_forward_flops = int(
            round(
                4 * bsz * t * self.num_experts * d * self.hidden_dim * active_ratio
                + 2 * bsz * t * d * self.num_experts
            )
        )
        return out_infer, None, None, active_ratio, token_ratios


class VanillaSparseMoEFFN(nn.Module):
    """Figure 3 baseline: Vanilla Top-k + Softmax Sparse-MoE (with optional Load-Balance loss)."""

    track_custom_flops = True

    def __init__(
        self,
        num_tokens: int,
        d_model: int,
        num_experts: int = 4,
        expert_expansion: float = 0.5,
        target_sparsity: float = 0.5,
        use_load_balance: bool = False,
        lb_weight: float = 1e-2,
        dropout: float = 0.1,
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

    def forward(
        self, s: Tensor
    ) -> tuple[Tensor, Tensor | None, Tensor | None, float, Tensor]:
        bsz, t, d = s.shape
        ne = self.num_experts
        x_tbd = s.transpose(0, 1).contiguous()

        logits = (torch.bmm(x_tbd, self.router_w) + self.router_b).transpose(0, 1)  # (B, T, N_e)
        probs = torch.softmax(logits, dim=-1)

        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_weights = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        gates = torch.zeros_like(probs)
        gates.scatter_(-1, topk_idx, topk_weights)

        # Compute experts
        x_exp = x_tbd.unsqueeze(1).expand(t, ne, bsz, d).reshape(t * ne, bsz, d)
        h = torch.bmm(x_exp, self.w1.view(t * ne, d, self.hidden_dim)) + self.b1.view(t * ne, 1, self.hidden_dim)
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
            # Switch-Transformer auxiliary load-balancing loss per token
            dispatch_frac = (gates > 0).to(probs.dtype).mean(dim=0)  # (T, N_e)
            router_prob = probs.mean(dim=0)                           # (T, N_e)
            reg_loss = self.lb_weight * ne * (dispatch_frac * router_prob).sum(dim=-1).mean()

        active_ratio = self.top_k / self.num_experts
        token_ratios = torch.full((t,), active_ratio, device=s.device)
        self.last_active_ratio = active_ratio
        self.last_token_active_ratios = token_ratios
        self.last_forward_flops = int(
            round(
                4 * bsz * t * self.top_k * d * self.hidden_dim
                + 2 * bsz * t * d * ne
            )
        )
        return out, None, reg_loss, active_ratio, token_ratios


class RankMixerBlock(nn.Module):
    """Single RankMixer Block (Section 3.1, Eq. 1):
      S_{n-1} = LN(TokenMixing(X_{n-1}) + X_{n-1})
      X_n     = LN(PFFN(S_{n-1}) + S_{n-1})
    """

    def __init__(self, cfg: RankMixerConfig) -> None:
        super().__init__()
        self.use_skip = cfg.use_skip
        self.ffn_mode = cfg.ffn_mode

        # 1. Token Mixing module
        if cfg.mixing_mode == "token_mixing":
            self.mixer: nn.Module = MultiHeadTokenMixing(cfg.num_tokens, cfg.d_model)
        elif cfg.mixing_mode == "none":
            self.mixer = nn.Identity()
        elif cfg.mixing_mode == "all_concat_mlp":
            self.mixer = AllConcatMLPMixing(cfg.num_tokens, cfg.d_model)
        elif cfg.mixing_mode == "all_share":
            self.mixer = AllShareMixing(cfg.num_tokens, cfg.d_model)
        elif cfg.mixing_mode == "self_attention":
            self.mixer = SelfAttentionMixing(cfg.num_tokens, cfg.d_model, dropout=cfg.dropout)
        else:
            raise ValueError(f"Unknown mixing_mode: {cfg.mixing_mode}")

        self.norm1: nn.Module = nn.LayerNorm(cfg.d_model) if cfg.use_layernorm else nn.Identity()

        # 2. Per-Token FFN (Dense, Shared, DTSI-SMoE, or Vanilla-SMoE)
        if cfg.ffn_mode == "per_token":
            self.ffn: nn.Module = PerTokenFFN(
                cfg.num_tokens, cfg.d_model, expansion=cfg.ffn_expansion, dropout=cfg.dropout
            )
        elif cfg.ffn_mode == "shared":
            self.ffn = SharedFFN(cfg.d_model, expansion=cfg.ffn_expansion, dropout=cfg.dropout)
        elif cfg.ffn_mode == "dtsi_smoe":
            self.ffn = DTSISparseMoEFFN(
                num_tokens=cfg.num_tokens,
                d_model=cfg.d_model,
                num_experts=cfg.num_experts,
                expert_expansion=cfg.expert_expansion,
                target_sparsity=cfg.target_sparsity,
                l1_lambda=cfg.moe_l1_lambda,
                l1_adapt_rate=cfg.moe_l1_adapt_rate,
                dropout=cfg.dropout,
            )
        elif cfg.ffn_mode in ("vanilla_smoe", "balanced_smoe"):
            self.ffn = VanillaSparseMoEFFN(
                num_tokens=cfg.num_tokens,
                d_model=cfg.d_model,
                num_experts=cfg.num_experts,
                expert_expansion=cfg.expert_expansion,
                target_sparsity=cfg.target_sparsity,
                use_load_balance=(cfg.ffn_mode == "balanced_smoe"),
                lb_weight=cfg.moe_lb_weight,
                dropout=cfg.dropout,
            )
        else:
            raise ValueError(f"Unknown ffn_mode: {cfg.ffn_mode}")

        self.norm2: nn.Module = nn.LayerNorm(cfg.d_model) if cfg.use_layernorm else nn.Identity()

    def forward(
        self, x: Tensor, x_infer: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None, Tensor | None, float, Tensor | None]:
        mixed = self.mixer(x)
        s = self.norm1(mixed + x if self.use_skip else mixed)

        if isinstance(self.ffn, (DTSISparseMoEFFN, VanillaSparseMoEFFN)):
            v_main, v_infer, reg_loss, active_ratio, token_ratios = self.ffn(s)
            out_main = self.norm2(v_main + s if self.use_skip else v_main)

            out_infer: Tensor | None = None
            if v_infer is not None:
                # Propagate DTSI sparse-inference stream for auxiliary task supervision
                s_base = s if x_infer is None else self.norm1(self.mixer(x_infer) + x_infer if self.use_skip else self.mixer(x_infer))
                out_infer = self.norm2(v_infer + s_base if self.use_skip else v_infer)
            return out_main, out_infer, reg_loss, active_ratio, token_ratios

        v = self.ffn(s)
        out = self.norm2(v + s if self.use_skip else v)
        return out, None, None, 1.0, None


class RankMixer(nn.Module):
    """Full RankMixer Ranking Model (Dense or Sparse-MoE, Multi-Task)."""

    def __init__(self, meta: DatasetMeta, cfg: RankMixerConfig) -> None:
        super().__init__()
        self.meta = meta
        self.cfg = cfg

        self.encoder = SemanticFeatureEncoder(
            meta,
            id_dim=cfg.id_emb_dim,
            cat_dim=cfg.cat_emb_dim,
            ctx_dim=cfg.ctx_emb_dim,
        )
        self.tokenizer = SemanticTokenizer(
            input_dim=self.encoder.total_dim,
            num_tokens=cfg.num_tokens,
            d_model=cfg.d_model,
        )
        self.blocks = nn.ModuleList([RankMixerBlock(cfg) for _ in range(cfg.num_layers)])
        self.final_norm = nn.LayerNorm(cfg.d_model) if cfg.use_layernorm else nn.Identity()

        # Multi-task prediction head over mean-pooled token representation (Section 3.1)
        num_tasks = len(meta.task_names)
        self.head = nn.Linear(cfg.d_model, num_tasks)

    def forward(self, batch: dict[str, Tensor]) -> ModelOutput:
        e_input = self.encoder(batch)            # (B, D_in)
        x = self.tokenizer(e_input)              # (B, T, D)
        x_infer: Tensor | None = None

        reg_losses: list[Tensor] = []
        active_ratios: list[float] = []
        token_ratio_list: list[Tensor] = []

        for block in self.blocks:
            x, x_infer, reg_loss, active_ratio, tok_ratios = block(x, x_infer)
            if reg_loss is not None:
                reg_losses.append(reg_loss)
            active_ratios.append(active_ratio)
            if tok_ratios is not None:
                token_ratio_list.append(tok_ratios)

        # Mean pooling across T tokens (Section 3.1)
        pooled = self.final_norm(x).mean(dim=1)  # (B, D)
        logits = self.head(pooled)

        aux_logits: Tensor | None = None
        if x_infer is not None:
            aux_logits = self.head(self.final_norm(x_infer).mean(dim=1))

        total_reg = sum(reg_losses) if reg_losses else None
        mean_active = sum(active_ratios) / len(active_ratios) if active_ratios else 1.0
        tok_ratio_tensor = torch.stack(token_ratio_list, dim=0) if token_ratio_list else None

        return ModelOutput(
            logits=logits,
            aux_logits=aux_logits,
            reg_loss=total_reg,
            active_ratio=mean_active,
            token_active_ratios=tok_ratio_tensor,
        )
