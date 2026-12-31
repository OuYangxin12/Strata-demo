"""Model configuration presets for Strata-Edu.

Supports three model families on the same Strata 3-tier MoE engine:
1. `strata_edu`: Synthetic hybrid GDN+QSA+MoE teaching presets (`tiny`, `teaching`, `demo_4090d`).
2. `hf_moe`: Real HuggingFace Sparse MoE checkpoints (Qwen3-MoE, Qwen2-MoE, OLMoE).
3. `qwen38_gguf`: Real Qwen3.8-Flash-Next GGUF checkpoints (HC gated residual + GDN + Gated QSA + MoE).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

from strata_edu.quant.q4 import DEFAULT_GROUP_SIZE, ExpertBlobLayout


@dataclass
class HybridMoEConfig:
    """Unified configuration for synthetic Strata-Edu, HF Small-MoE, and Qwen3.8-Flash-Next."""

    # Family identifier: "strata_edu" | "hf_moe" | "qwen38_gguf"
    arch_family: str = "strata_edu"

    vocab_size: int = 512
    n_layers: int = 8
    hidden_dim: int = 256

    # QSA / Standard Attention geometry
    n_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int = 32
    qsa_every: int = 4  # Every 4th layer is QSA (1 = all layers full attention, e.g. HF MoE)
    use_qk_norm: bool = False  # True for Qwen3-MoE, OLMoE, and Qwen3.8 QSA
    qkv_bias: bool = False     # True for Qwen2-MoE / Qwen1.5-MoE-A2.7B
    qsa_gated_q: bool = False  # True for Qwen3.8 QSA (`attn_q` projects q | gate per head)

    # GDN (Gated DeltaNet) geometry (used on non-QSA layers)
    gdn_heads: int = 4                   # value heads (ssm_v_heads)
    gdn_k_heads: Optional[int] = None    # key/query heads (ssm_k_heads); None -> equals gdn_heads
    gdn_head_dim: int = 32               # ssm_state_size
    gdn_conv_kernel: int = 4
    gdn_exact_qwen38: bool = False       # Exact Qwen3.8 GDN (conv->silu->split, softplus*a, ssm_norm*sigmoid(z))

    # Hyper-Connections (Gated Residual stack `R[hc, n_embd]`, used in Qwen3.8-Flash-Next)
    hc_count: int = 0   # 0 = standard residual; 4 = Qwen3.8 4-stream hyper-connection
    hc_lr: int = 0      # Low-rank bottleneck width (320 in Qwen3.8)

    # Sparse MoE geometry
    n_experts: int = 16
    top_k: int = 4
    moe_inter_dim: int = 128
    shared_inter_dim: int = 128
    use_shared_expert: bool = True       # False for Qwen3-MoE & OLMoE; True for Qwen2-MoE & Qwen3.8
    use_shared_expert_gate: bool = False # True for Qwen2-MoE & Qwen3.8 (sigmoid scalar gate)
    norm_topk_prob: bool = True          # Softmax over all logits -> top-k -> renormalize
    router_bias: bool = True             # True for synthetic Zipf bias; False for HF/Qwen3.8
    group_size: int = DEFAULT_GROUP_SIZE

    # Optional PLE (N-gram Prompt/Lookup Embedding)
    use_ple: bool = True
    ple_table_size: int = 1024
    ple_dim: int = 64

    # Context & RoPE
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    rope_dim: Optional[int] = None       # Partial RoPE width (None -> head_dim; 64 for Qwen3.8)
    rope_interleaved: bool = True        # True for synthetic presets; False (NEOX half-split) for HF & Qwen3.8
    rms_norm_eps: float = 1e-6

    # Special token IDs (populated by real model loaders)
    bos_token_id: Optional[int] = None
    eos_token_id: Optional[int] = None

    @property
    def effective_rope_dim(self) -> int:
        return self.head_dim if self.rope_dim is None else self.rope_dim

    @property
    def effective_gdn_k_heads(self) -> int:
        return self.gdn_heads if self.gdn_k_heads is None else self.gdn_k_heads

    @property
    def gdn_value_dim(self) -> int:
        return self.gdn_heads * self.gdn_head_dim

    @property
    def gdn_conv_channels(self) -> int:
        if self.gdn_exact_qwen38:
            return (2 * self.effective_gdn_k_heads + self.gdn_heads) * self.gdn_head_dim
        return self.gdn_heads * self.gdn_head_dim

    @property
    def has_hyper_connections(self) -> bool:
        return self.hc_count > 0

    def is_qsa_layer(self, layer_idx: int) -> bool:
        if self.qsa_every <= 1:
            return True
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
        """Ultra-fast synthetic config for unit tests (runs in milliseconds on CPU)."""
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
        """Balanced synthetic config for interactive walkthroughs on CPU or RTX 4090D."""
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

    @classmethod
    def qwen38_tiny_gguf(cls) -> "HybridMoEConfig":
        """Tiny exact-geometry Qwen3.8-Flash-Next config for GGUF loader & parity testing."""
        return cls(
            arch_family="qwen38_gguf",
            vocab_size=320,
            n_layers=4,
            hidden_dim=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=32,
            qsa_every=4,
            use_qk_norm=True,
            qkv_bias=False,
            qsa_gated_q=True,
            gdn_heads=4,
            gdn_k_heads=2,
            gdn_head_dim=16,
            gdn_conv_kernel=4,
            gdn_exact_qwen38=True,
            hc_count=4,
            hc_lr=32,
            n_experts=8,
            top_k=2,
            moe_inter_dim=64,
            shared_inter_dim=64,
            use_shared_expert=True,
            use_shared_expert_gate=True,
            norm_topk_prob=True,
            router_bias=False,
            group_size=32,
            use_ple=False,
            max_seq_len=512,
            rope_theta=1e7,
            rope_dim=16,
            rope_interleaved=False,
            rms_norm_eps=1e-6,
            bos_token_id=0,
            eos_token_id=1,
        )
