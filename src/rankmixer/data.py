"""Pure Python stdlib + PyTorch data pipeline for MovieLens-1M.

Constructs four heterogeneous semantic feature groups aligned with RankMixer Section 3.2:
  1. User Profile features (user_id, gender, age, occupation, zip_prefix, causal user stats)
  2. Candidate / Item features (item_id, release_decade, primary_genre, multi-hot genres, item popularity)
  3. Causal Sequence features (last-K interacted items & feedback ratings before current timestamp)
  4. Context & Cross features (hour, weekday, causal user-item genre overlap, history length, recency)

Zero external dependencies beyond PyTorch and the Python standard library.
"""

from __future__ import annotations

import math
import re
import urllib.request
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import Tensor

from rankmixer.config import DatasetMeta


ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
MAX_GENRES_PER_ITEM = 6
YEAR_RE = re.compile(r"\((\d{4})\)\s*$")


@dataclass(slots=True)
class SplitTensors:
    """Contiguous tensor dictionary for a single dataset split."""

    data: dict[str, Tensor]

    @property
    def num_samples(self) -> int:
        return int(self.data["user_id"].shape[0])


@dataclass(slots=True)
class ML1MDataset:
    """Preprocessed MovieLens-1M dataset with strict per-user chronological splits."""

    meta: DatasetMeta
    train: SplitTensors
    val: SplitTensors
    test: SplitTensors


def _download_ml1m(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = data_dir / "ml-1m"
    if (raw_dir / "ratings.dat").exists() and (raw_dir / "users.dat").exists() and (raw_dir / "movies.dat").exists():
        return raw_dir

    zip_path = data_dir / "ml-1m.zip"
    if not zip_path.exists():
        print(f"[Data] Downloading MovieLens-1M from {ML1M_URL} -> {zip_path} ...")
        urllib.request.urlretrieve(ML1M_URL, zip_path)

    print(f"[Data] Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)
    return raw_dir


def _bucketize_count(value: int, edges: tuple[int, ...]) -> int:
    for idx, edge in enumerate(edges):
        if value < edge:
            return idx
    return len(edges)


def _bucketize_float(value: float, edges: tuple[float, ...]) -> int:
    for idx, edge in enumerate(edges):
        if value < edge:
            return idx
    return len(edges)


def load_or_prepare_ml1m(
    data_dir: str | Path = "data/ml-1m",
    max_seq_len: int = 20,
    max_users: int | None = None,
) -> ML1MDataset:
    """Download, preprocess (strictly causal), and cache MovieLens-1M as a .pt bundle."""
    root = Path(data_dir)
    cache_name = f"ml1m_seq{max_seq_len}_u{max_users or 'all'}.pt"
    cache_path = root / cache_name

    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        return ML1MDataset(
            meta=DatasetMeta(**payload["meta"]),
            train=SplitTensors(payload["train"]),
            val=SplitTensors(payload["val"]),
            test=SplitTensors(payload["test"]),
        )

    raw_dir = _download_ml1m(root)

    # 1. Parse users.dat: UserID::Gender::Age::Occupation::Zip-code
    gender_map: dict[str, int] = {"F": 0, "M": 1}
    age_vocab: dict[str, int] = {}
    occ_vocab: dict[str, int] = {}
    zip_vocab: dict[str, int] = {}
    user_id_map: dict[int, int] = {}
    user_info: dict[int, tuple[int, int, int, int]] = {}

    with (raw_dir / "users.dat").open("r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            if len(parts) != 5:
                continue
            raw_uid = int(parts[0])
            if max_users is not None and len(user_id_map) >= max_users:
                continue
            uid = user_id_map.setdefault(raw_uid, len(user_id_map) + 1)
            g = gender_map.get(parts[1], 0)
            a = age_vocab.setdefault(parts[2], len(age_vocab))
            o = occ_vocab.setdefault(parts[3], len(occ_vocab))
            z_prefix = parts[4][:3]
            z = zip_vocab.setdefault(z_prefix, len(zip_vocab))
            user_info[uid] = (g, a, o, z)

    # 2. Parse movies.dat: MovieID::Title::Genres
    item_id_map: dict[int, int] = {}
    genre_vocab: dict[str, int] = {}  # 1-indexed; 0 reserved for padding
    decade_vocab: dict[int, int] = {}
    item_info: dict[int, tuple[int, int, list[int]]] = {}

    with (raw_dir / "movies.dat").open("r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            if len(parts) != 3:
                continue
            raw_mid = int(parts[0])
            mid = item_id_map.setdefault(raw_mid, len(item_id_map) + 1)
            match = YEAR_RE.search(parts[1])
            decade = (int(match.group(1)) // 10) * 10 if match else 0
            dec_id = decade_vocab.setdefault(decade, len(decade_vocab))

            genres = [g for g in parts[2].split("|") if g]
            g_ids = [genre_vocab.setdefault(g, len(genre_vocab) + 1) for g in genres][:MAX_GENRES_PER_ITEM]
            primary_g = g_ids[0] if g_ids else 0
            padded_g = g_ids + [0] * (MAX_GENRES_PER_ITEM - len(g_ids))
            item_info[mid] = (dec_id, primary_g, padded_g)

    # 3. Parse ratings.dat: UserID::MovieID::Rating::Timestamp
    user_events: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    with (raw_dir / "ratings.dat").open("r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            if len(parts) != 4:
                continue
            raw_uid = int(parts[0])
            raw_mid = int(parts[1])
            if raw_uid not in user_id_map or raw_mid not in item_id_map:
                continue
            uid = user_id_map[raw_uid]
            mid = item_id_map[raw_mid]
            rating = int(parts[2])
            ts = int(parts[3])
            user_events[uid].append((ts, mid, rating))

    # First pass: sort per-user events chronologically and compute train-only item popularity
    item_train_counts: dict[int, int] = defaultdict(int)
    for uid, events in user_events.items():
        events.sort(key=lambda x: (x[0], x[1]))
        n = len(events)
        n_train = max(1, int(n * 0.8))
        for ts, mid, _ in events[:n_train]:
            item_train_counts[mid] += 1

    act_edges = (5, 15, 30, 60, 120, 250, 500)
    rating_edges = (2.5, 3.0, 3.3, 3.6, 3.9, 4.2, 4.5)
    pop_edges = (5, 20, 60, 150, 350, 700, 1200)
    overlap_edges = (0.01, 0.25, 0.50, 0.75, 0.99)
    hist_len_edges = (1, 3, 6, 10, 15, 20)
    recency_edges = (10, 60, 600, 3600, 86400, 604800, 2592000)

    def make_buffers() -> dict[str, list]:
        return {
            "user_id": [],
            "gender": [],
            "age": [],
            "occupation": [],
            "zip_prefix": [],
            "user_act_bucket": [],
            "user_rating_bucket": [],
            "item_id": [],
            "decade": [],
            "primary_genre": [],
            "item_genres": [],
            "item_pop_bucket": [],
            "hist_item_ids": [],
            "hist_ratings": [],
            "hist_len": [],
            "hour": [],
            "weekday": [],
            "genre_overlap_bucket": [],
            "hist_len_bucket": [],
            "recency_bucket": [],
            "label_like": [],
            "label_strong_like": [],
        }

    splits = {
        "train": make_buffers(),
        "val": make_buffers(),
        "test": make_buffers(),
    }

    # Second pass: build strictly causal features per user
    for uid, events in user_events.items():
        n = len(events)
        if n < 5:
            continue
        n_train = int(n * 0.8)
        n_val = int(n * 0.9)

        g, a, o, z = user_info[uid]
        hist_items: list[int] = []
        hist_rats: list[int] = []
        liked_genres: set[int] = set()
        rating_sum = 0.0
        prev_ts: int | None = None

        for idx, (ts, mid, rating) in enumerate(events):
            if idx < n_train:
                split_name = "train"
            elif idx < n_val:
                split_name = "val"
            else:
                split_name = "test"

            dec_id, primary_g, padded_g = item_info[mid]

            # Causal user statistics
            past_cnt = idx
            act_b = _bucketize_count(past_cnt, act_edges)
            mean_r = (rating_sum / past_cnt) if past_cnt > 0 else 3.5
            rat_b = _bucketize_float(mean_r, rating_edges)

            # Item popularity (from train split only)
            pop_b = _bucketize_count(item_train_counts.get(mid, 0), pop_edges)

            # Causal sequence (last max_seq_len items)
            seq_i = hist_items[-max_seq_len:]
            seq_r = hist_rats[-max_seq_len:]
            seq_len = len(seq_i)
            if seq_len < max_seq_len:
                pad = max_seq_len - seq_len
                seq_i_pad = seq_i + [0] * pad
                seq_r_pad = seq_r + [0] * pad
            else:
                seq_i_pad = list(seq_i)
                seq_r_pad = list(seq_r)

            # Context & Cross features
            dt = datetime.fromtimestamp(ts, tz=timezone.utc)
            hour = dt.hour
            weekday = dt.weekday()

            item_g_set = {gid for gid in padded_g if gid != 0}
            if item_g_set and liked_genres:
                overlap = len(item_g_set & liked_genres) / len(item_g_set)
            else:
                overlap = 0.0
            overlap_b = _bucketize_float(overlap, overlap_edges)
            hlen_b = _bucketize_count(seq_len, hist_len_edges)
            delta_t = (ts - prev_ts) if prev_ts is not None else 99999999
            rec_b = _bucketize_count(max(0, delta_t), recency_edges)

            buf = splits[split_name]
            buf["user_id"].append(uid)
            buf["gender"].append(g)
            buf["age"].append(a)
            buf["occupation"].append(o)
            buf["zip_prefix"].append(z)
            buf["user_act_bucket"].append(act_b)
            buf["user_rating_bucket"].append(rat_b)
            buf["item_id"].append(mid)
            buf["decade"].append(dec_id)
            buf["primary_genre"].append(primary_g)
            buf["item_genres"].append(padded_g)
            buf["item_pop_bucket"].append(pop_b)
            buf["hist_item_ids"].append(seq_i_pad)
            buf["hist_ratings"].append(seq_r_pad)
            buf["hist_len"].append(seq_len)
            buf["hour"].append(hour)
            buf["weekday"].append(weekday)
            buf["genre_overlap_bucket"].append(overlap_b)
            buf["hist_len_bucket"].append(hlen_b)
            buf["recency_bucket"].append(rec_b)
            buf["label_like"].append(1.0 if rating >= 4 else 0.0)
            buf["label_strong_like"].append(1.0 if rating == 5 else 0.0)

            # Update causal history AFTER recording features for current event
            hist_items.append(mid)
            hist_rats.append(rating)
            rating_sum += rating
            if rating >= 4:
                liked_genres.update(item_g_set)
            prev_ts = ts

    def to_tensors(buf: dict[str, list]) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {}
        for k, v in buf.items():
            if k.startswith("label_"):
                out[k] = torch.tensor(v, dtype=torch.float32)
            else:
                out[k] = torch.tensor(v, dtype=torch.long)
        return out

    meta = DatasetMeta(
        num_users=len(user_id_map) + 1,
        num_genders=2,
        num_ages=len(age_vocab),
        num_occupations=len(occ_vocab),
        num_zips=len(zip_vocab),
        num_user_act_buckets=len(act_edges) + 1,
        num_user_rating_buckets=len(rating_edges) + 1,
        num_items=len(item_id_map) + 1,
        num_decades=len(decade_vocab),
        num_genres=len(genre_vocab) + 1,
        num_item_pop_buckets=len(pop_edges) + 1,
        num_hours=24,
        num_weekdays=7,
        num_overlap_buckets=len(overlap_edges) + 1,
        num_hist_len_buckets=len(hist_len_edges) + 1,
        num_recency_buckets=len(recency_edges) + 1,
        max_seq_len=max_seq_len,
    )

    train_t = to_tensors(splits["train"])
    val_t = to_tensors(splits["val"])
    test_t = to_tensors(splits["test"])

    payload = {
        "meta": {
            "num_users": meta.num_users,
            "num_genders": meta.num_genders,
            "num_ages": meta.num_ages,
            "num_occupations": meta.num_occupations,
            "num_zips": meta.num_zips,
            "num_user_act_buckets": meta.num_user_act_buckets,
            "num_user_rating_buckets": meta.num_user_rating_buckets,
            "num_items": meta.num_items,
            "num_decades": meta.num_decades,
            "num_genres": meta.num_genres,
            "num_item_pop_buckets": meta.num_item_pop_buckets,
            "num_hours": meta.num_hours,
            "num_weekdays": meta.num_weekdays,
            "num_overlap_buckets": meta.num_overlap_buckets,
            "num_hist_len_buckets": meta.num_hist_len_buckets,
            "num_recency_buckets": meta.num_recency_buckets,
            "max_seq_len": meta.max_seq_len,
            "task_names": meta.task_names,
        },
        "train": train_t,
        "val": val_t,
        "test": test_t,
    }
    torch.save(payload, cache_path)
    print(
        f"[Data] Saved cached ML-1M -> {cache_path} "
        f"(train={train_t['user_id'].numel():,}, val={val_t['user_id'].numel():,}, test={test_t['user_id'].numel():,})"
    )
    return ML1MDataset(
        meta=meta,
        train=SplitTensors(train_t),
        val=SplitTensors(val_t),
        test=SplitTensors(test_t),
    )


class TensorBatchLoader:
    """Zero-overhead pure PyTorch mini-batch iterator over contiguous split tensors.

    Supports GPU preloading (when dataset fits in VRAM, e.g. ML-1M is ~150MB) or
    fast CPU pinned-memory slicing with non_blocking transfer for NVIDIA CUDA.
    """

    def __init__(
        self,
        split: SplitTensors,
        batch_size: int,
        shuffle: bool = False,
        device: torch.device | str = "cpu",
        preload_to_device: bool = True,
        seed: int = 42,
    ) -> None:
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.device = torch.device(device)
        self.n = split.num_samples
        self.seed = seed
        self._epoch = 0

        if preload_to_device and self.device.type == "cuda":
            self.data = {k: v.to(self.device, non_blocking=True) for k, v in split.data.items()}
            self._on_device = True
        else:
            self.data = split.data
            self._on_device = False

    def __len__(self) -> int:
        return math.ceil(self.n / self.batch_size)

    def __iter__(self):
        if self.shuffle:
            gen = torch.Generator(device=self.device if self._on_device else "cpu")
            gen.manual_seed(self.seed + self._epoch)
            indices = torch.randperm(self.n, generator=gen, device=gen.device)
        else:
            indices = None
        self._epoch += 1

        for start in range(0, self.n, self.batch_size):
            end = min(start + self.batch_size, self.n)
            if indices is None:
                batch = {k: v[start:end] for k, v in self.data.items()}
            else:
                idx = indices[start:end]
                batch = {k: v.index_select(0, idx) for k, v in self.data.items()}
            if not self._on_device and self.device.type != "cpu":
                batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
            yield batch
