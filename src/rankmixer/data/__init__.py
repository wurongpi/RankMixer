"""Data pipelines and high-throughput batch loaders for Criteo-45M."""

from rankmixer.data.criteo import (
    CRITEO_NUM_DENSE,
    CRITEO_NUM_SPARSE,
    CriteoDataset,
    CriteoSplit,
    build_synthetic_criteo,
    download_criteo_dac,
    load_criteo_dataset,
    preprocess_criteo_tsv,
)
from rankmixer.data.loader import CriteoBatchLoader


__all__ = [
    "CRITEO_NUM_DENSE",
    "CRITEO_NUM_SPARSE",
    "CriteoBatchLoader",
    "CriteoDataset",
    "CriteoSplit",
    "build_synthetic_criteo",
    "download_criteo_dac",
    "load_criteo_dataset",
    "preprocess_criteo_tsv",
]
