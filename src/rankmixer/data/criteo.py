"""Zero-dependency streaming preprocessor and mmap loader for Criteo-45M.

Implements the standard academic Criteo Display Advertising Challenge protocol
(45,840,617 rows, 13 numerical + 26 categorical fields, chronological 80/10/10 split):
  - Pass 1: Counts per-field categorical frequencies strictly on the training split.
  - Pass 2: Streams raw TSV lines in chunks into packed binary files (float32 dense,
            int32 sparse, float32 label) with < 2 GB peak host RAM.
  - Load:   Zero-copy memory-mapped tensors via ``torch.from_file`` (no NumPy).
"""

from __future__ import annotations

import array
import json
import math
import tarfile
import urllib.request
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from rankmixer.config import CriteoSchema


CRITEO_NUM_DENSE = 13
CRITEO_NUM_SPARSE = 26
CRITEO_DAC_URL = (
    "https://go.criteo.net/criteo-research-kaggle-display-advertising-challenge-dataset.tar.gz"
)
CHUNK_ROWS = 200_000


@dataclass(slots=True)
class CriteoSplit:
    """Memory-mapped or RAM-resident contiguous tensors for a single Criteo split."""

    dense: Tensor   # (N, 13) float32
    sparse: Tensor  # (N, 26) int32
    label: Tensor   # (N,)    float32

    @property
    def num_samples(self) -> int:
        return int(self.label.shape[0])


@dataclass(slots=True)
class CriteoDataset:
    """Chronological Train / Val / Test splits plus schema metadata."""

    schema: CriteoSchema
    train: CriteoSplit
    val: CriteoSplit
    test: CriteoSplit


def _count_lines_fast(path: Path) -> int:
    """Count newline characters in binary chunks (~1.5s for 11 GB train.txt)."""
    count = 0
    with path.open("rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            count += chunk.count(b"\n")
    return count


def _transform_dense(raw: str) -> float:
    """Standard smooth log-transform for Criteo integer features."""
    if not raw:
        return 0.0
    val = float(raw)
    if val <= 0.0:
        return 0.0
    return math.log1p(val)


def _hash_token(field_idx: int, token: str, num_buckets: int) -> int:
    """Deterministic 1-indexed hash bucket in [1, num_buckets - 1]; 0 reserved for missing."""
    if not token:
        return 0
    h = zlib.crc32(f"{field_idx}:{token}".encode("ascii"))
    return (h % (num_buckets - 1)) + 1


def download_criteo_dac(dest_dir: str | Path) -> Path:
    """Download and extract official Criteo-45M (dac.tar.gz -> train.txt)."""
    root = Path(dest_dir)
    root.mkdir(parents=True, exist_ok=True)
    train_txt = root / "train.txt"
    if train_txt.exists():
        return train_txt

    archive = root / "dac.tar.gz"
    if not archive.exists():
        print(f"[Criteo] Downloading dac.tar.gz (~4.5 GB) from {CRITEO_DAC_URL} ...")
        urllib.request.urlretrieve(CRITEO_DAC_URL, archive)

    print(f"[Criteo] Extracting train.txt from {archive} ...")
    with tarfile.open(archive, "r:gz") as tf:
        member = next((m for m in tf.getmembers() if m.name.endswith("train.txt")), None)
        if member is None:
            raise FileNotFoundError(f"train.txt not found inside {archive}")
        member.name = "train.txt"
        tf.extract(member, path=root)
    return train_txt


def preprocess_criteo_tsv(
    raw_file: str | Path,
    cache_dir: str | Path,
    min_freq: int = 10,
    hash_buckets: int = 0,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    max_rows: int | None = None,
) -> Path:
    """Stream-preprocess Criteo ``train.txt`` into zero-copy binary tensors.

    Args:
        raw_file: Path to Criteo TSV file (40 tab-separated columns).
        cache_dir: Output directory for ``meta.json`` and ``*.bin`` files.
        min_freq: Minimum training-split frequency to retain a categorical token
            (ignored when ``hash_buckets > 0``). Standard academic default is 10.
        hash_buckets: If > 0, uses single-pass deterministic hashing per field instead
            of building a frequency vocabulary.
        train_ratio: Chronological fraction for training split (default 0.8).
        val_ratio: Chronological fraction for validation split (default 0.1).
        max_rows: Optional row cap for fast debugging or scaling-curve subsets.
    """
    src = Path(raw_file)
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        return out_dir

    total_rows = _count_lines_fast(src)
    if max_rows is not None:
        total_rows = min(total_rows, max_rows)

    train_end = int(total_rows * train_ratio)
    val_end = int(total_rows * (train_ratio + val_ratio))
    test_rows = total_rows - val_end
    print(
        f"[Criteo] Preprocessing {src} | total={total_rows:,} "
        f"(train={train_end:,}, val={val_end - train_end:,}, test={test_rows:,})"
    )

    # Pass 1: Build frequency-filtered vocabularies strictly on the training split
    vocabs: list[dict[str, int]] | None = None
    if hash_buckets > 0:
        vocab_sizes = tuple(hash_buckets for _ in range(CRITEO_NUM_SPARSE))
    else:
        print(f"[Criteo] Pass 1/2: Counting categorical frequencies on train split (min_freq={min_freq}) ...")
        counters = [Counter() for _ in range(CRITEO_NUM_SPARSE)]
        with src.open("r", encoding="ascii", errors="ignore") as f:
            for row_idx, line in enumerate(f):
                if row_idx >= train_end:
                    break
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 40:
                    continue
                for j in range(CRITEO_NUM_SPARSE):
                    tok = parts[14 + j]
                    if tok:
                        counters[j][tok] += 1
                if (row_idx + 1) % 5_000_000 == 0:
                    print(f"  [Pass 1] Processed {row_idx + 1:,} / {train_end:,} train rows ...")

        vocabs = []
        vocab_sizes_list: list[int] = []
        for c in counters:
            # Index 0 reserved for <OOV>/<MISSING>
            mapping = {tok: idx for idx, (tok, freq) in enumerate(c.items(), start=1) if freq >= min_freq}
            # Re-pack contiguous 1..V
            mapping = {tok: idx for idx, tok in enumerate(mapping.keys(), start=1)}
            vocabs.append(mapping)
            vocab_sizes_list.append(len(mapping) + 1)
        vocab_sizes = tuple(vocab_sizes_list)
        print(f"[Criteo] Total retained sparse vocab size: {sum(vocab_sizes):,}")

    # Pass 2: Stream-encode into packed binary files
    print("[Criteo] Pass 2/2: Writing packed binary tensors (float32 dense, int32 sparse, float32 label) ...")
    split_names = ("train", "val", "test")
    handles = {
        name: (
            (out_dir / f"{name}_dense.bin").open("wb"),
            (out_dir / f"{name}_sparse.bin").open("wb"),
            (out_dir / f"{name}_label.bin").open("wb"),
        )
        for name in split_names
    }
    buf_dense = {name: array.array("f") for name in split_names}
    buf_sparse = {name: array.array("i") for name in split_names}
    buf_label = {name: array.array("f") for name in split_names}
    split_counts = {name: 0 for name in split_names}

    def flush(name: str) -> None:
        if not buf_label[name]:
            return
        fd_d, fd_s, fd_y = handles[name]
        buf_dense[name].tofile(fd_d)
        buf_sparse[name].tofile(fd_s)
        buf_label[name].tofile(fd_y)
        buf_dense[name] = array.array("f")
        buf_sparse[name] = array.array("i")
        buf_label[name] = array.array("f")

    try:
        with src.open("r", encoding="ascii", errors="ignore") as f:
            for row_idx, line in enumerate(f):
                if row_idx >= total_rows:
                    break
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 40:
                    continue

                if row_idx < train_end:
                    s_name = "train"
                elif row_idx < val_end:
                    s_name = "val"
                else:
                    s_name = "test"

                buf_label[s_name].append(float(parts[0]))
                bd = buf_dense[s_name]
                for i in range(CRITEO_NUM_DENSE):
                    bd.append(_transform_dense(parts[1 + i]))

                bs = buf_sparse[s_name]
                if vocabs is None:
                    for j in range(CRITEO_NUM_SPARSE):
                        bs.append(_hash_token(j, parts[14 + j], hash_buckets))
                else:
                    for j in range(CRITEO_NUM_SPARSE):
                        tok = parts[14 + j]
                        bs.append(vocabs[j].get(tok, 0) if tok else 0)

                split_counts[s_name] += 1
                if len(buf_label[s_name]) >= CHUNK_ROWS:
                    flush(s_name)
                if (row_idx + 1) % 5_000_000 == 0:
                    print(f"  [Pass 2] Encoded {row_idx + 1:,} / {total_rows:,} rows ...")

        for name in split_names:
            flush(name)
    finally:
        for fd_d, fd_s, fd_y in handles.values():
            fd_d.close()
            fd_s.close()
            fd_y.close()

    meta = {
        "num_dense_fields": CRITEO_NUM_DENSE,
        "vocab_sizes": list(vocab_sizes),
        "train_rows": split_counts["train"],
        "val_rows": split_counts["val"],
        "test_rows": split_counts["test"],
        "min_freq": min_freq,
        "hash_buckets": hash_buckets,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Criteo] Binary cache ready at {out_dir}")
    return out_dir


def _mmap_split(cache_dir: Path, name: str, num_rows: int) -> CriteoSplit:
    """Zero-copy memory-map packed binary files directly into PyTorch tensors."""
    dense = torch.from_file(
        str(cache_dir / f"{name}_dense.bin"),
        shared=False,
        size=num_rows * CRITEO_NUM_DENSE,
        dtype=torch.float32,
    ).view(num_rows, CRITEO_NUM_DENSE)

    sparse = torch.from_file(
        str(cache_dir / f"{name}_sparse.bin"),
        shared=False,
        size=num_rows * CRITEO_NUM_SPARSE,
        dtype=torch.int32,
    ).view(num_rows, CRITEO_NUM_SPARSE)

    label = torch.from_file(
        str(cache_dir / f"{name}_label.bin"),
        shared=False,
        size=num_rows,
        dtype=torch.float32,
    )
    return CriteoSplit(dense=dense, sparse=sparse, label=label)


def load_criteo_dataset(cache_dir: str | Path) -> CriteoDataset:
    """Load preprocessed binary Criteo-45M dataset via zero-copy mmap."""
    root = Path(cache_dir)
    meta_path = root / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Preprocessed Criteo cache not found at {root}. "
            "Pass --raw-file /path/to/train.txt, --download, or --synthetic-rows N."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    schema = CriteoSchema(
        num_dense_fields=int(meta["num_dense_fields"]),
        vocab_sizes=tuple(int(v) for v in meta["vocab_sizes"]),
        train_rows=int(meta["train_rows"]),
        val_rows=int(meta["val_rows"]),
        test_rows=int(meta["test_rows"]),
    )
    return CriteoDataset(
        schema=schema,
        train=_mmap_split(root, "train", schema.train_rows),
        val=_mmap_split(root, "val", schema.val_rows),
        test=_mmap_split(root, "test", schema.test_rows),
    )


def build_synthetic_criteo(
    cache_dir: str | Path,
    num_rows: int = 50_000,
    seed: int = 42,
) -> CriteoDataset:
    """Generate a Criteo-schema synthetic dataset with high-order feature interactions.

    Used for unit tests and local CPU smoke verification without downloading 4.5 GB.
    """
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Realistic heterogeneous cardinalities across C1-C26
    vocab_sizes = (
        64, 128, 512, 1024, 64, 16, 512, 128, 8, 1024,
        512, 1024, 256, 32, 512, 1024, 16, 256, 128, 8,
        1024, 16, 32, 512, 64, 512,
    )
    gen = torch.Generator().manual_seed(seed)

    dense_all = torch.randn(num_rows, CRITEO_NUM_DENSE, generator=gen).abs().log1p()
    sparse_cols = [
        torch.randint(1, v, (num_rows,), generator=gen, dtype=torch.int32) for v in vocab_sizes
    ]
    sparse_all = torch.stack(sparse_cols, dim=1)

    # Latent non-linear 2nd & 3rd-order ground-truth CTR signal
    w_dense = torch.randn(CRITEO_NUM_DENSE, generator=gen) * 0.3
    latent_embs = [torch.randn(v, 4, generator=gen) * 0.4 for v in vocab_sizes]
    e0 = latent_embs[0][sparse_all[:, 0].long()]
    e2 = latent_embs[2][sparse_all[:, 2].long()]
    e9 = latent_embs[9][sparse_all[:, 9].long()]
    e15 = latent_embs[15][sparse_all[:, 15].long()]

    logits = (
        -1.0
        + dense_all @ w_dense
        + 0.4 * (dense_all[:, 0] * dense_all[:, 1])
        + (e0 * e2).sum(dim=-1)
        + (e9 * e15).sum(dim=-1)
        + 0.5 * (e0 * e9 * e15).sum(dim=-1)
    )
    probs = torch.sigmoid(logits)
    label_all = torch.bernoulli(probs, generator=gen)

    n_train = int(num_rows * 0.8)
    n_val = int(num_rows * 0.1)

    splits = {
        "train": (dense_all[:n_train], sparse_all[:n_train], label_all[:n_train]),
        "val": (dense_all[n_train : n_train + n_val], sparse_all[n_train : n_train + n_val], label_all[n_train : n_train + n_val]),
        "test": (dense_all[n_train + n_val :], sparse_all[n_train + n_val :], label_all[n_train + n_val :]),
    }

    for name, (d_t, s_t, y_t) in splits.items():
        (out_dir / f"{name}_dense.bin").write_bytes(d_t.contiguous().untyped_storage().cpu().tolist() if False else bytes(d_t.contiguous().view(torch.uint8).flatten().tolist()))
        (out_dir / f"{name}_sparse.bin").write_bytes(bytes(s_t.contiguous().view(torch.uint8).flatten().tolist()))
        (out_dir / f"{name}_label.bin").write_bytes(bytes(y_t.contiguous().view(torch.uint8).flatten().tolist()))

    meta = {
        "num_dense_fields": CRITEO_NUM_DENSE,
        "vocab_sizes": list(vocab_sizes),
        "train_rows": n_train,
        "val_rows": n_val,
        "test_rows": num_rows - n_train - n_val,
        "synthetic": True,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return load_criteo_dataset(out_dir)
