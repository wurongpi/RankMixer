"""RankMixer: Scaling Up Ranking Models in Industrial Recommenders (arXiv:2507.15551v3).

Pure modern PyTorch academic reproduction with zero external dependencies.
"""

from rankmixer.baselines import AutoInt, DCNv2, DLRMMLP
from rankmixer.config import DatasetMeta, RankMixerConfig, TrainConfig
from rankmixer.experiments import main
from rankmixer.modules import (
    DTSISparseMoEFFN,
    MultiHeadTokenMixing,
    PerTokenFFN,
    RankMixer,
    RankMixerBlock,
    SemanticFeatureEncoder,
    SemanticTokenizer,
    VanillaSparseMoEFFN,
)

__all__ = [
    "AutoInt",
    "DCNv2",
    "DLRMMLP",
    "DTSISparseMoEFFN",
    "DatasetMeta",
    "MultiHeadTokenMixing",
    "PerTokenFFN",
    "RankMixer",
    "RankMixerBlock",
    "RankMixerConfig",
    "SemanticFeatureEncoder",
    "SemanticTokenizer",
    "TrainConfig",
    "VanillaSparseMoEFFN",
    "main",
]
