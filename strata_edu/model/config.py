"""Model configuration presets for Strata-Edu (mirroring Qwen3.8-Flash-Next hybrid MoE)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Any

from strata_edu.quant.q4 import DEFAULT_GROUP_SIZE, ExpertBlobLayout


@dataclass
class HybridMoEConfig:
    """Configuration for a Strata-style Hybrid Attention (GDN + QSA) + Sparse MoE model.

    Layer pattern:
        By default `qsa_every = 4`, so layers 3, 7, 11, ... are QSA (full GQA attention
        with INT8 KV cache) and all other layers (3/4 of total) are GDN (Gated DeltaNet
        linear recurrence + causal depthwise conv), mirroring Qwen3.8-Flash-Next's 36 GDN / 12 QSA split.
    """

    vocab_size: int = 512
    n_layers: int = 8
    hidden_dim: int = 256
    # QSA (Full Attention) geometry
    n_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int = 32
    qsa_every: int = 4  # Every 4th layer (idx % 4 == 3) is QSA; others are GDN
    # GDN (Gated DeltaNet) geometry
    gdn_heads: int = 4
    gdn_head_dim: int = 32
    gdn_conv_kernel: int = 4
    # Sparse MoE geometry
    n_experts: int = 16
    top_k: int = 4
    moe_inter_dim: int = 128
    shared_inter_dim: int = 128
    group_size: int = DEFAULT_GROUP_SIZE
    # Optional PLE (N-gram Prompt/Lookup Embedding, classic Strata feature)
    use_ple: bool = True
    ple_table_size: int = 1024
    ple_dim: int = 64
    # Context & RoPE
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6

    def is_qsa_layer(self, layer_idx: int) -> bool:
        return (layer_idx + 1) % self.qsa_every == 0

    def is_gdn_layer(self, layer_idx: int) -> bool:
        return not self.is_qsa_layer(layer_idx)

    @property
    def n_qsa_layers(self) -> int:
        return sum(1 for i in range(self.n_layers) if self.is_qsa_layer(i))

    @property
    def n_gdn_layers(self) -> int:
        return self.n_layers - self.n_qsa_layers

    @property
    def total_expert_pairs(self) -> int:
        return self.n_layers * self.n_experts

    @property
    def expert_layout(self) -> ExpertBlobLayout:
        return ExpertBlobLayout.create(self.hidden_dim, self.moe_inter_dim, self.group_size)

    def qsa_ordinal(self, layer_idx: int) -> int:
        if not self.is_qsa_layer(layer_idx):
            raise ValueError(f"Layer {layer_idx} is not a QSA layer")
        return sum(1 for i in range(layer_idx) if self.is_qsa_layer(i))

    def gdn_ordinal(self, layer_idx: int) -> int:
        if not self.is_gdn_layer(layer_idx):
            raise ValueError(f"Layer {layer_idx} is not a GDN layer")
        return sum(1 for i in range(layer_idx) if self.is_gdn_layer(i))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HybridMoEConfig":
        return cls(**data)

    @classmethod
    def tiny(cls) -> "HybridMoEConfig":
        """Ultra-fast config for unit tests (runs in milliseconds on CPU)."""
        return cls(
            vocab_size=320,
            n_layers=4,
            hidden_dim=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            qsa_every=4,
            gdn_heads=2,
            gdn_head_dim=16,
            gdn_conv_kernel=4,
            n_experts=8,
            top_k=2,
            moe_inter_dim=64,
            shared_inter_dim=64,
            group_size=32,
            use_ple=True,
            ple_table_size=256,
            ple_dim=32,
            max_seq_len=512,
        )

    @classmethod
    def teaching(cls) -> "HybridMoEConfig":
        """Balanced config for interactive walkthroughs on CPU or RTX 4090D."""
        return cls(
            vocab_size=512,
            n_layers=8,
            hidden_dim=256,
            n_heads=8,
            n_kv_heads=2,
            head_dim=32,
            qsa_every=4,
            gdn_heads=4,
            gdn_head_dim=32,
            gdn_conv_kernel=4,
            n_experts=32,
            top_k=4,
            moe_inter_dim=256,
            shared_inter_dim=256,
            group_size=32,
            use_ple=True,
            ple_table_size=1024,
            ple_dim=64,
            max_seq_len=2048,
        )

    @classmethod
    def demo_4090d(cls) -> "HybridMoEConfig":
        """Larger synthetic MoE config sized to observe real VRAM/RAM tiering & Triton speedups on RTX 4090D."""
        return cls(
            vocab_size=1024,
            n_layers=16,
            hidden_dim=1024,
            n_heads=16,
            n_kv_heads=4,
            head_dim=64,
            qsa_every=4,
            gdn_heads=8,
            gdn_head_dim=64,
            gdn_conv_kernel=4,
            n_experts=64,
            top_k=6,
            moe_inter_dim=1024,
            shared_inter_dim=1024,
            group_size=32,
            use_ple=True,
            ple_table_size=4096,
            ple_dim=128,
            max_seq_len=8192,
        )
