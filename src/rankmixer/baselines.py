"""Pure modern PyTorch SOTA recommendation baselines (Table 1 of RankMixer).

All baselines share the exact same SemanticFeatureEncoder as RankMixer so offline
AUC / UAUC / Params / FLOPs comparisons isolate the dense interaction architecture.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from rankmixer.config import DatasetMeta
from rankmixer.modules import ModelOutput, SemanticFeatureEncoder


class DLRMMLP(nn.Module):
    """DLRM-MLP baseline (Table 1): vanilla MLP over concatenated feature embeddings."""

    def __init__(
        self,
        meta: DatasetMeta,
        hidden_dims: tuple[int, ...] = (512, 256, 128),
        id_dim: int = 32,
        cat_dim: int = 16,
        ctx_dim: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = SemanticFeatureEncoder(meta, id_dim=id_dim, cat_dim=cat_dim, ctx_dim=ctx_dim)
        layers: list[nn.Module] = []
        in_dim = self.encoder.total_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(in_dim, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout)])
            in_dim = h
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Linear(in_dim, len(meta.task_names))

    def forward(self, batch: dict[str, Tensor]) -> ModelOutput:
        x = self.encoder(batch)
        h = self.mlp(x)
        return ModelOutput(logits=self.head(h))


class CrossNetV2(nn.Module):
    """Explicit polynomial feature crossing from DCNv2 (Wang et al., WWW 2021 [33])."""

    def __init__(self, in_dim: int, num_layers: int = 3, low_rank: int | None = None) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.low_rank = low_rank
        if low_rank is None:
            self.weights = nn.ModuleList([nn.Linear(in_dim, in_dim) for _ in range(num_layers)])
        else:
            self.u_layers = nn.ModuleList([nn.Linear(in_dim, low_rank, bias=False) for _ in range(num_layers)])
            self.v_layers = nn.ModuleList([nn.Linear(low_rank, in_dim, bias=True) for _ in range(num_layers)])

    def forward(self, x0: Tensor) -> Tensor:
        x = x0
        for i in range(self.num_layers):
            if self.low_rank is None:
                cross = self.weights[i](x)
            else:
                cross = self.v_layers[i](self.u_layers[i](x))
            x = x0 * cross + x
        return x


class DCNv2(nn.Module):
    """Parallel DCNv2 baseline (Table 1): CrossNetV2 + Deep MLP."""

    def __init__(
        self,
        meta: DatasetMeta,
        cross_layers: int = 3,
        low_rank: int | None = 64,
        deep_dims: tuple[int, ...] = (512, 256),
        id_dim: int = 32,
        cat_dim: int = 16,
        ctx_dim: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = SemanticFeatureEncoder(meta, id_dim=id_dim, cat_dim=cat_dim, ctx_dim=ctx_dim)
        in_dim = self.encoder.total_dim
        self.cross_net = CrossNetV2(in_dim, num_layers=cross_layers, low_rank=low_rank)

        deep_layers: list[nn.Module] = []
        d_in = in_dim
        for h in deep_dims:
            deep_layers.extend([nn.Linear(d_in, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout)])
            d_in = h
        self.deep_net = nn.Sequential(*deep_layers)
        self.head = nn.Linear(in_dim + d_in, len(meta.task_names))

    def forward(self, batch: dict[str, Tensor]) -> ModelOutput:
        x0 = self.encoder(batch)
        c = self.cross_net(x0)
        d = self.deep_net(x0)
        return ModelOutput(logits=self.head(torch.cat([c, d], dim=-1)))


class AutoIntLayer(nn.Module):
    """Single AutoInt multi-head self-attention interacting layer using PyTorch SDPA."""

    track_custom_flops = True

    def __init__(self, d_model: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.res_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = dropout
        self.last_forward_flops = 0

    def forward(self, x: Tensor) -> Tensor:
        bsz, n_fields, d = x.shape
        qkv = self.qkv(x).view(bsz, n_fields, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        self.last_forward_flops = 4 * bsz * n_fields * n_fields * d
        attn = attn.transpose(1, 2).contiguous().view(bsz, n_fields, d)
        return self.norm(F.relu(attn + self.res_proj(x)))


class AutoInt(nn.Module):
    """AutoInt baseline (Song et al., CIKM 2019 [28], Table 1)."""

    def __init__(
        self,
        meta: DatasetMeta,
        d_model: int = 64,
        num_layers: int = 3,
        num_heads: int = 4,
        id_dim: int = 32,
        cat_dim: int = 16,
        ctx_dim: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = SemanticFeatureEncoder(meta, id_dim=id_dim, cat_dim=cat_dim, ctx_dim=ctx_dim)
        # Project each heterogeneous field into unified d_model space
        self.field_projs = nn.ModuleList(
            [nn.Linear(f_dim, d_model) for f_dim in self.encoder.field_dims]
        )
        self.layers = nn.ModuleList(
            [AutoIntLayer(d_model, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.head = nn.Linear(len(self.encoder.field_dims) * d_model, len(meta.task_names))

    def forward(self, batch: dict[str, Tensor]) -> ModelOutput:
        fields = self.encoder.forward_fields(batch)
        x = torch.stack([proj(f) for proj, f in zip(self.field_projs, fields)], dim=1)  # (B, F, D)
        for layer in self.layers:
            x = layer(x)
        return ModelOutput(logits=self.head(x.reshape(x.shape[0], -1)))
