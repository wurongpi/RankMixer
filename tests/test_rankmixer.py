"""Pure Python unittest + PyTorch verification suite for RankMixer."""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from rankmixer.baselines import AutoInt, DCNv2, DLRMMLP
from rankmixer.config import DatasetMeta, RankMixerConfig
from rankmixer.metrics import binary_auc, count_parameters, estimate_dense_flops_per_batch, user_auc
from rankmixer.modules import MultiHeadTokenMixing, PerTokenFFN, RankMixer


def _make_dummy_meta() -> DatasetMeta:
    return DatasetMeta(
        num_users=50,
        num_genders=2,
        num_ages=7,
        num_occupations=21,
        num_zips=20,
        num_user_act_buckets=8,
        num_user_rating_buckets=8,
        num_items=80,
        num_decades=10,
        num_genres=19,
        num_item_pop_buckets=8,
        num_hours=24,
        num_weekdays=7,
        num_overlap_buckets=6,
        num_hist_len_buckets=7,
        num_recency_buckets=8,
        max_seq_len=10,
    )


def _make_dummy_batch(meta: DatasetMeta, bsz: int = 16) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return {
        "user_id": torch.randint(1, meta.num_users, (bsz,), generator=g),
        "gender": torch.randint(0, meta.num_genders, (bsz,), generator=g),
        "age": torch.randint(0, meta.num_ages, (bsz,), generator=g),
        "occupation": torch.randint(0, meta.num_occupations, (bsz,), generator=g),
        "zip_prefix": torch.randint(0, meta.num_zips, (bsz,), generator=g),
        "user_act_bucket": torch.randint(0, meta.num_user_act_buckets, (bsz,), generator=g),
        "user_rating_bucket": torch.randint(0, meta.num_user_rating_buckets, (bsz,), generator=g),
        "item_id": torch.randint(1, meta.num_items, (bsz,), generator=g),
        "decade": torch.randint(0, meta.num_decades, (bsz,), generator=g),
        "primary_genre": torch.randint(1, meta.num_genres, (bsz,), generator=g),
        "item_genres": torch.randint(0, meta.num_genres, (bsz, 6), generator=g),
        "item_pop_bucket": torch.randint(0, meta.num_item_pop_buckets, (bsz,), generator=g),
        "hist_item_ids": torch.randint(0, meta.num_items, (bsz, meta.max_seq_len), generator=g),
        "hist_ratings": torch.randint(0, 6, (bsz, meta.max_seq_len), generator=g),
        "hist_len": torch.randint(0, meta.max_seq_len + 1, (bsz,), generator=g),
        "hour": torch.randint(0, meta.num_hours, (bsz,), generator=g),
        "weekday": torch.randint(0, meta.num_weekdays, (bsz,), generator=g),
        "genre_overlap_bucket": torch.randint(0, meta.num_overlap_buckets, (bsz,), generator=g),
        "hist_len_bucket": torch.randint(0, meta.num_hist_len_buckets, (bsz,), generator=g),
        "recency_bucket": torch.randint(0, meta.num_recency_buckets, (bsz,), generator=g),
        "label_like": torch.randint(0, 2, (bsz,), generator=g).float(),
        "label_strong_like": torch.randint(0, 2, (bsz,), generator=g).float(),
    }


class TestRankMixer(unittest.TestCase):
    def test_multi_head_token_mixing_exact_eq3_eq4(self) -> None:
        bsz, t, d = 4, 8, 64
        dh = d // t
        x = torch.randn(bsz, t, d)
        mixer = MultiHeadTokenMixing(num_tokens=t, d_model=d)
        self.assertEqual(sum(p.numel() for p in mixer.parameters()), 0)

        s = mixer(x)
        self.assertEqual(s.shape, (bsz, t, d))

        # Reference explicit Eq. 3 & Eq. 4
        for h in range(t):
            expected_sh = torch.cat([x[:, tok, h * dh : (h + 1) * dh] for tok in range(t)], dim=-1)
            self.assertTrue(torch.allclose(s[:, h, :], expected_sh, atol=1e-6))

        # Involution property when H == T
        self.assertTrue(torch.allclose(mixer(s), x, atol=1e-6))

    def test_per_token_ffn_matches_naive_loop(self) -> None:
        bsz, t, d = 5, 4, 32
        x = torch.randn(bsz, t, d)
        pffn = PerTokenFFN(num_tokens=t, d_model=d, expansion=2.0, dropout=0.0)
        pffn.eval()

        fused = pffn(x)
        naive_chunks = []
        for tok in range(t):
            h = F.gelu(x[:, tok, :] @ pffn.w1[tok] + pffn.b1[tok])
            y = h @ pffn.w2[tok] + pffn.b2[tok]
            naive_chunks.append(y)
        naive = torch.stack(naive_chunks, dim=1)
        self.assertTrue(torch.allclose(fused, naive, atol=1e-5))

    def test_auc_and_uauc_with_ties(self) -> None:
        y_true = torch.tensor([0.0, 1.0, 0.0, 1.0])
        y_score = torch.tensor([0.1, 0.4, 0.4, 0.9])
        # Pairs: (0.1<0.4), (0.1<0.9), (0.4==0.4 -> 0.5), (0.4<0.9) => 3.5 / 4 = 0.875
        self.assertAlmostEqual(binary_auc(y_true, y_score), 0.875, places=6)

        uids = torch.tensor([1, 1, 2, 2, 3, 3])
        yt = torch.tensor([0.0, 1.0, 0.0, 1.0, 1.0, 1.0])  # user 3 has only positives -> skipped
        ys = torch.tensor([0.2, 0.8, 0.9, 0.1, 0.5, 0.6])  # user 1 AUC=1.0, user 2 AUC=0.0 -> mean 0.5
        self.assertAlmostEqual(user_auc(uids, yt, ys), 0.5, places=6)

    def test_all_models_forward_backward_and_flops(self) -> None:
        meta = _make_dummy_meta()
        batch = _make_dummy_batch(meta, bsz=8)

        models = {
            "DLRM-MLP": DLRMMLP(meta, hidden_dims=(64, 32)),
            "DCNv2": DCNv2(meta, cross_layers=2, low_rank=16, deep_dims=(64, 32)),
            "AutoInt": AutoInt(meta, d_model=32, num_layers=2, num_heads=4),
            "RM-Dense": RankMixer(meta, RankMixerConfig(num_tokens=4, d_model=32, num_layers=2)),
            "RM-NoSkip": RankMixer(meta, RankMixerConfig(num_tokens=4, d_model=32, num_layers=2, use_skip=False)),
            "RM-NoMix": RankMixer(meta, RankMixerConfig(num_tokens=4, d_model=32, num_layers=2, mixing_mode="none")),
            "RM-NoLN": RankMixer(meta, RankMixerConfig(num_tokens=4, d_model=32, num_layers=2, use_layernorm=False)),
            "RM-SharedFFN": RankMixer(meta, RankMixerConfig(num_tokens=4, d_model=32, num_layers=2, ffn_mode="shared")),
            "RM-ConcatMLP": RankMixer(meta, RankMixerConfig(num_tokens=4, d_model=32, num_layers=2, mixing_mode="all_concat_mlp")),
            "RM-AllShare": RankMixer(meta, RankMixerConfig(num_tokens=4, d_model=32, num_layers=2, mixing_mode="all_share")),
            "RM-SelfAttn": RankMixer(meta, RankMixerConfig(num_tokens=4, d_model=32, num_layers=2, mixing_mode="self_attention")),
            "RM-DTSI-SMoE": RankMixer(meta, RankMixerConfig(num_tokens=4, d_model=32, num_layers=2, ffn_mode="dtsi_smoe", num_experts=4, target_sparsity=0.5)),
            "RM-Vanilla-SMoE": RankMixer(meta, RankMixerConfig(num_tokens=4, d_model=32, num_layers=2, ffn_mode="vanilla_smoe", num_experts=4, target_sparsity=0.5)),
            "RM-Balanced-SMoE": RankMixer(meta, RankMixerConfig(num_tokens=4, d_model=32, num_layers=2, ffn_mode="balanced_smoe", num_experts=4, target_sparsity=0.5)),
        }

        targets = torch.stack([batch["label_like"], batch["label_strong_like"]], dim=-1)
        for name, model in models.items():
            with self.subTest(model=name):
                model.train()
                out = model(batch)
                self.assertEqual(out.logits.shape, (8, 2))
                loss = F.binary_cross_entropy_with_logits(out.logits, targets)
                if out.aux_logits is not None:
                    loss = 0.5 * (loss + F.binary_cross_entropy_with_logits(out.aux_logits, targets))
                if out.reg_loss is not None:
                    loss = loss + out.reg_loss
                loss.backward()

                # Verify DTSI trains both h_train and h_infer routers
                if name == "RM-DTSI-SMoE":
                    blk_ffn = model.blocks[0].ffn
                    self.assertIsNotNone(blk_ffn.router_train_w.grad)
                    self.assertIsNotNone(blk_ffn.router_infer_w.grad)

                # Verify eval mode & FLOPs profiler
                model.eval()
                eval_out = model(batch)
                self.assertIsNone(eval_out.aux_logits)
                flops = estimate_dense_flops_per_batch(model, batch, batch_size=512)
                self.assertGreater(flops, 0)
                params = count_parameters(model)
                self.assertGreater(params["dense"], 0)


if __name__ == "__main__":
    unittest.main()
