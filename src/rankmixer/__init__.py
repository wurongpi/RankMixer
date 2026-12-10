"""RankMixer: Scaling Up Ranking Models in Industrial Recommenders (arXiv:2507.15551v3).

Pure modern PyTorch academic reproduction on Criteo-45M with zero external dependencies.
"""

from rankmixer.config import CriteoSchema, RankMixerConfig, TrainConfig
from rankmixer.models import (
    DLRMMLP,
    AutoInt,
    CriteoFeatureEncoder,
    DCNv2,
    DTSISparseMoEFFN,
    ModelOutput,
    MultiHeadTokenMixing,
    PerTokenFFN,
    RankMixer,
    RankMixerBlock,
    SemanticTokenizer,
    VanillaSparseMoEFFN,
)


__all__ = [
    "AutoInt",
    "CriteoFeatureEncoder",
    "CriteoSchema",
    "DCNv2",
    "DLRMMLP",
    "DTSISparseMoEFFN",
    "ModelOutput",
    "MultiHeadTokenMixing",
    "PerTokenFFN",
    "RankMixer",
    "RankMixerBlock",
    "RankMixerConfig",
    "SemanticTokenizer",
    "TrainConfig",
    "VanillaSparseMoEFFN",
]
