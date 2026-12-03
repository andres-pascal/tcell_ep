"""Unified HLA backbone adapter layer (academic Linux/WSL2/Docker, open-source, external TSV)."""

from .academic import (
    MixMHC2predAdapter,
    MixMHCpredAdapter,
    NetMHCIIpanAdapter,
    NetMHCpanAdapter,
    NetMHCstabpanAdapter,
)
from .base import ConsensusAggregator, HLABackboneAdapter, SubprocessRunner
from .deep_embeddings import ALL_EMBED_COLS, ATT_COLS, BigMHCELGPUExtractor
from .esm2_embeddings import ESM2_DIM, ESM2GPUResidueEmbedder
from .external_io import ExternalTSVAdapter
from .factory import build_configured_adapters
from .opensource import BuiltInFastPWMAdapter, MHCflurryAdapter, PepsickleAdapter

__all__ = [
    "ALL_EMBED_COLS",
    "ATT_COLS",
    "BigMHCELGPUExtractor",
    "BuiltInFastPWMAdapter",
    "ConsensusAggregator",
    "ESM2GPUResidueEmbedder",
    "ESM2_DIM",
    "ExternalTSVAdapter",
    "HLABackboneAdapter",
    "MHCflurryAdapter",
    "MixMHC2predAdapter",
    "MixMHCpredAdapter",
    "NetMHCIIpanAdapter",
    "NetMHCpanAdapter",
    "NetMHCstabpanAdapter",
    "PepsickleAdapter",
    "SubprocessRunner",
    "build_configured_adapters",
]
