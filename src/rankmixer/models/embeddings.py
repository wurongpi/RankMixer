"""Hardware-aligned fused Criteo-45M feature encoder (Section 3.2)."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from rankmixer.config import CriteoSchema
from rankmixer.data.loader import CriteoBatch


class CriteoFeatureEncoder(nn.Module):
    """Encodes 13 numerical + 26 categorical Criteo fields into unified embeddings.

    Hardware optimizations for NVIDIA CUDA:
      - Fuses all 26 categorical lookup tables into one contiguous ``nn.Embedding``
        with constant field offsets, replacing 26 small kernel launches with a single gather.
      - Vectorizes all 13 numerical field projections into one elementwise broadcast op.
      - Groups fields by semantic/cardinality order (dense stats -> low-card -> high-card IDs)
        so SemanticTokenizer (Eq. 2) partitions coherent feature subspaces into tokens.
    """

    def __init__(self, schema: CriteoSchema, embed_dim: int = 16) -> None:
        super().__init__()
        self.schema = schema
        self.embed_dim = embed_dim
        self.num_dense = schema.num_dense_fields
        self.num_sparse = schema.num_sparse_fields
        self.total_fields = schema.total_fields
        self.total_dim = self.total_fields * embed_dim

        # Per-field linear projection for the 13 continuous numerical features: (1, 13, E)
        self.dense_weight = nn.Parameter(torch.empty(1, self.num_dense, embed_dim))
        self.dense_bias = nn.Parameter(torch.zeros(1, self.num_dense, embed_dim))
        nn.init.normal_(self.dense_weight, mean=0.0, std=0.02)

        # Single fused sparse embedding table across all 26 categorical fields
        offsets: list[int] = []
        running = 0
        for v in schema.vocab_sizes:
            offsets.append(running)
            running += v
        self.total_vocab_size = running
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long).unsqueeze(0))

        self.sparse_embedding = nn.Embedding(self.total_vocab_size, embed_dim)
        nn.init.normal_(self.sparse_embedding.weight, mean=0.0, std=0.02)

        # Order sparse fields by ascending cardinality so adjacent fields share semantic granularity
        card_order = sorted(range(self.num_sparse), key=lambda i: schema.vocab_sizes[i])
        self.register_buffer("sparse_order", torch.tensor(card_order, dtype=torch.long))

    def forward_fields(self, batch: CriteoBatch) -> Tensor:
        """Return semantically ordered per-field embeddings of shape ``(B, 39, E)``."""
        dense_emb = batch.dense.unsqueeze(-1) * self.dense_weight + self.dense_bias  # (B, 13, E)
        sparse_idx = batch.sparse.long() + self.offsets
        sparse_emb = self.sparse_embedding(sparse_idx)  # (B, 26, E)
        sparse_emb = sparse_emb.index_select(1, self.sparse_order)
        return torch.cat([dense_emb, sparse_emb], dim=1)  # (B, 39, E)

    def forward(self, batch: CriteoBatch) -> Tensor:
        """Return concatenated embedding vector ``e_input`` of shape ``(B, 39 * E)``."""
        fields = self.forward_fields(batch)
        return fields.reshape(fields.shape[0], self.total_dim)
