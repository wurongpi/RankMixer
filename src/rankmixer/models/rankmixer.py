"""Core RankMixer architecture (arXiv:2507.15551v3, Sections 3.1-3.3)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from rankmixer.config import CriteoSchema, RankMixerConfig
from rankmixer.data.loader import CriteoBatch
from rankmixer.models.embeddings import CriteoFeatureEncoder
from rankmixer.models.moe import DTSISparseMoEFFN, VanillaSparseMoEFFN


@dataclass(slots=True)
class ModelOutput:
    """Structured forward output for CTR prediction and DTSI-MoE supervision."""

    logits: Tensor  # (B,) binary CTR logits
    aux_logits: Tensor | None = None  # (B,) DTSI h_infer logits during training
    reg_loss: Tensor | None = None  # Scalar L1 sparsity or load-balance loss
    active_ratio: float = 1.0  # Mean fraction of active experts
    token_active_ratios: Tensor | None = None  # (L, T) per-layer, per-token activation rates


class SemanticTokenizer(nn.Module):
    """Semantic-based Feature Tokenization (Section 3.2, Eq. 2).

    Partitions ``e_input`` into ``T`` fixed-width semantic chunks and projects each chunk
    into ``D`` dimensions via a single fused batched GEMM (``torch.bmm``).
    """

    track_custom_flops = True

    def __init__(self, input_dim: int, num_tokens: int, d_model: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_tokens = num_tokens
        self.d_model = d_model
        self.chunk_dim = math.ceil(input_dim / num_tokens)
        self.padded_dim = self.chunk_dim * num_tokens

        self.weight = nn.Parameter(torch.empty(num_tokens, self.chunk_dim, d_model))
        self.bias = nn.Parameter(torch.zeros(num_tokens, 1, d_model))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.last_forward_flops = 0

    def forward(self, e_input: Tensor) -> Tensor:
        bsz = e_input.shape[0]
        if self.padded_dim > self.input_dim:
            e_input = F.pad(e_input, (0, self.padded_dim - self.input_dim))
        chunks = e_input.view(bsz, self.num_tokens, self.chunk_dim).transpose(0, 1).contiguous()
        tokens = torch.bmm(chunks, self.weight) + self.bias
        self.last_forward_flops = 2 * bsz * self.num_tokens * self.chunk_dim * self.d_model
        return tokens.transpose(0, 1).contiguous()  # (B, T, D)


class MultiHeadTokenMixing(nn.Module):
    """Parameter-Free Multi-Head Token Mixing (Section 3.3.1, Eq. 3-4).

    Divides each token ``x_t`` into ``H = T`` heads of size ``D // H`` and recombines the
    ``h``-th head across all ``T`` tokens into ``s^h`` with zero parameters and zero FLOPs.
    """

    def __init__(self, num_tokens: int, d_model: int) -> None:
        super().__init__()
        if d_model % num_tokens != 0:
            raise ValueError("d_model must be divisible by num_tokens (H = T)")
        self.num_tokens = num_tokens
        self.num_heads = num_tokens
        self.head_dim = d_model // num_tokens

    def forward(self, x: Tensor) -> Tensor:
        bsz, t, d = x.shape
        return (
            x.view(bsz, t, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
            .view(bsz, self.num_heads, d)
        )


class AllConcatMLPMixing(nn.Module):
    """Table 3 ablation: Concatenates all tokens, applies one dense MLP, then splits back."""

    def __init__(self, num_tokens: int, d_model: int) -> None:
        super().__init__()
        total = num_tokens * d_model
        self.proj = nn.Linear(total, total)

    def forward(self, x: Tensor) -> Tensor:
        bsz, t, d = x.shape
        return self.proj(x.reshape(bsz, t * d)).view(bsz, t, d)


class AllShareMixing(nn.Module):
    """Table 3 ablation: Projects concatenated tokens into one vector shared by all tokens."""

    def __init__(self, num_tokens: int, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Linear(num_tokens * d_model, d_model)

    def forward(self, x: Tensor) -> Tensor:
        bsz, t, d = x.shape
        shared = self.proj(x.reshape(bsz, t * d))
        return shared.unsqueeze(1).expand(bsz, t, d).contiguous()


class SelfAttentionMixing(nn.Module):
    """Table 3 ablation: Standard Multi-Head Self-Attention via PyTorch SDPA."""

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
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            dropout_p=self.dropout if self.training else 0.0,
        )
        self.last_forward_flops = 4 * bsz * t * t * d
        return self.out_proj(out.transpose(1, 2).contiguous().view(bsz, t, d))


class PerTokenFFN(nn.Module):
    """Hardware-Aligned Fused Per-Token FFN (Section 3.3.2, Eq. 6-9 & Section 4.6).

    Processes each token with isolated parameters fused into two single batched GEMM
    kernels (``torch.bmm``) to maximize GPU MFU.
    """

    track_custom_flops = True

    def __init__(
        self,
        num_tokens: int,
        d_model: int,
        expansion: float = 2.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.d_model = d_model
        self.hidden_dim = max(1, int(round(d_model * expansion)))
        self.dropout = dropout

        self.w1 = nn.Parameter(torch.empty(num_tokens, d_model, self.hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(num_tokens, 1, self.hidden_dim))
        self.w2 = nn.Parameter(torch.empty(num_tokens, self.hidden_dim, d_model))
        self.b2 = nn.Parameter(torch.zeros(num_tokens, 1, d_model))

        for t in range(num_tokens):
            nn.init.kaiming_uniform_(self.w1[t], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.w2[t], a=math.sqrt(5))

        self.last_forward_flops = 0

    def forward(self, s: Tensor) -> Tensor:
        bsz = s.shape[0]
        x = s.transpose(0, 1).contiguous()  # (T, B, D)
        h = F.gelu(torch.bmm(x, self.w1) + self.b1)
        if self.dropout > 0.0:
            h = F.dropout(h, p=self.dropout, training=self.training)
        out = torch.bmm(h, self.w2) + self.b2
        self.last_forward_flops = 4 * bsz * self.num_tokens * self.d_model * self.hidden_dim
        return out.transpose(0, 1).contiguous()


class SharedFFN(nn.Module):
    """Table 2 ablation: Parameter-shared Transformer FFN across all tokens."""

    def __init__(self, d_model: int, expansion: float = 2.0, dropout: float = 0.0) -> None:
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


class RankMixerBlock(nn.Module):
    """Single RankMixer Block (Section 3.1, Eq. 1):
    S_{n-1} = LN(TokenMixing(X_{n-1}) + X_{n-1})
    X_n     = LN(PFFN(S_{n-1}) + S_{n-1})
    """

    def __init__(self, cfg: RankMixerConfig) -> None:
        super().__init__()
        self.use_skip = cfg.use_skip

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

        if isinstance(self.ffn, DTSISparseMoEFFN):
            s_infer: Tensor | None = None
            if x_infer is not None:
                m_inf = self.mixer(x_infer)
                s_infer = self.norm1(m_inf + x_infer if self.use_skip else m_inf)

            v_main, v_infer, reg_loss, active_ratio, token_ratios = self.ffn(s, s_infer=s_infer)
            out_main = self.norm2(v_main + s if self.use_skip else v_main)

            out_infer: Tensor | None = None
            if v_infer is not None:
                s_base = s if s_infer is None else s_infer
                out_infer = self.norm2(v_infer + s_base if self.use_skip else v_infer)
            return out_main, out_infer, reg_loss, active_ratio, token_ratios

        if isinstance(self.ffn, VanillaSparseMoEFFN):
            v_main, _, reg_loss, active_ratio, token_ratios = self.ffn(s)
            out_main = self.norm2(v_main + s if self.use_skip else v_main)
            return out_main, None, reg_loss, active_ratio, token_ratios

        v = self.ffn(s)
        out = self.norm2(v + s if self.use_skip else v)
        return out, None, None, 1.0, None


class RankMixer(nn.Module):
    """Full RankMixer CTR Ranking Model for Criteo-45M (Dense or Sparse-MoE)."""

    def __init__(self, schema: CriteoSchema, cfg: RankMixerConfig) -> None:
        super().__init__()
        self.schema = schema
        self.cfg = cfg

        self.encoder = CriteoFeatureEncoder(schema, embed_dim=cfg.embed_dim)
        self.tokenizer = SemanticTokenizer(
            input_dim=self.encoder.total_dim,
            num_tokens=cfg.num_tokens,
            d_model=cfg.d_model,
        )
        self.blocks = nn.ModuleList([RankMixerBlock(cfg) for _ in range(cfg.num_layers)])
        self.final_norm = nn.LayerNorm(cfg.d_model) if cfg.use_layernorm else nn.Identity()
        self.head = nn.Linear(cfg.d_model, 1)

    def forward(self, batch: CriteoBatch) -> ModelOutput:
        e_input = self.encoder(batch)
        x = self.tokenizer(e_input)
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
        logits = self.head(self.final_norm(x).mean(dim=1)).squeeze(-1)

        aux_logits: Tensor | None = None
        if x_infer is not None:
            aux_logits = self.head(self.final_norm(x_infer).mean(dim=1)).squeeze(-1)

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
