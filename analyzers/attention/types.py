"""Typed input models for forward-pass Attention (MHA, GQA, Cross-Attention, Causal, MLA)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

from utils import clamp


@dataclass
class AttentionProblemSpec:
    """Forward-pass Attention workload specification.

    Supports GQA (`num_q_heads % num_kv_heads == 0`), cross-attention (`seqlen_q != seqlen_kv`),
    causal masking, mixed precision + `'none'` dtype (0 bytes, e.g. `v_dtype='none'` for MLA),
    and equal Q/K/V/O `head_dim`.
    """

    batch: int
    num_q_heads: int
    num_kv_heads: int
    seqlen_q: int
    seqlen_kv: int
    head_dim: int
    causal: bool = False
    dtype: str = "bf16"
    q_dtype: Optional[str] = None
    k_dtype: Optional[str] = None
    v_dtype: Optional[str] = None
    mfma_dtype: Optional[str] = None
    out_dtype: Optional[str] = None
    softmax_exp: str = "on"   # "on" (hw 1/4-rate v_exp_f32 + packed softmax) | "off" (pure user VALU ops)
    valu_ops_qk: float = 0.0  # Hot-loop VALU ops per (BM x BN) score elem
    valu_ops_pv: float = 0.0  # Hot-loop VALU ops per (BN x D) KV elem
    valu_ops_o: float = 0.0   # Hot-loop VALU ops per (BM x D) O-tile elem per KV step

    VALID_SOFTMAX_EXP = ("on", "off")

    def __post_init__(self) -> None:
        for name, val in (
            ("batch", self.batch),
            ("num_q_heads", self.num_q_heads),
            ("num_kv_heads", self.num_kv_heads),
            ("seqlen_q", self.seqlen_q),
            ("seqlen_kv", self.seqlen_kv),
            ("head_dim", self.head_dim),
        ):
            if val <= 0:
                raise ValueError(f"{name} must be positive, got {val}")
        if self.num_q_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"GQA requires num_q_heads ({self.num_q_heads}) to be an integer multiple "
                f"of num_kv_heads ({self.num_kv_heads})"
            )
        if self.softmax_exp not in self.VALID_SOFTMAX_EXP:
            raise ValueError(f"softmax_exp must be one of {self.VALID_SOFTMAX_EXP}, got '{self.softmax_exp}'")
        if self.valu_ops_qk < 0 or self.valu_ops_pv < 0 or self.valu_ops_o < 0:
            raise ValueError("valu_ops_qk, valu_ops_pv, and valu_ops_o must be >= 0")
        if self.q_dtype is None:
            self.q_dtype = self.dtype
        if self.k_dtype is None:
            self.k_dtype = self.dtype
        if self.v_dtype is None:
            self.v_dtype = self.dtype

    @property
    def gqa_ratio(self) -> int:
        return self.num_q_heads // self.num_kv_heads

    @property
    def is_cross_attention(self) -> bool:
        return self.seqlen_q != self.seqlen_kv

    @property
    def causal_active_fraction(self) -> float:
        """Fraction of (Sq x Skv) attention matrix active under bottom-right causal mask."""
        if not self.causal:
            return 1.0
        sq, skv = float(self.seqlen_q), float(self.seqlen_kv)
        active = (sq * (skv - sq) + 0.5 * sq * (sq + 1.0)) if sq <= skv else (0.5 * skv * (skv + 1.0))
        return clamp(active / (sq * skv), 0.0, 1.0)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["gqa_ratio"] = self.gqa_ratio
        data["is_cross_attention"] = self.is_cross_attention
        data["causal_active_fraction"] = round(self.causal_active_fraction, 4)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AttentionProblemSpec":
        valid = {
            "batch", "num_q_heads", "num_kv_heads", "seqlen_q", "seqlen_kv",
            "head_dim", "causal", "dtype", "q_dtype", "k_dtype", "v_dtype",
            "mfma_dtype", "out_dtype", "softmax_exp", "valu_ops_qk", "valu_ops_pv", "valu_ops_o",
        }
        return cls(**{k: v for k, v in data.items() if k in valid})



@dataclass
class AttentionKernelConfig:
    """ASM-level FlashAttention forward-pass kernel hyperparameter configuration."""

    block_m: int
    block_n: int
    waves_m: int = 4
    waves_n: int = 1
    waves_d: int = 1
    wgs_per_cu: int = 1
    num_stages: int = 2
    k_unroll: Optional[int] = None  # Deprecated manual LDS fragment override (1 or >=2).
    split_kv: int = 1
    gqa_pack: str = "auto"                      # "auto" | "on" | "off"
    q_in_vgpr: bool = True                      # Pin Q in VGPRs across KV loop (False -> static Q in LDS)
    causal_schedule: str = "xcd_head_balanced"  # "naive" | "xcd_head_balanced" | "zig_zag"
    lds_mode: str = "auto"                      # "auto" | "kv" | "k_only" | "v_only" | "none"
    direct_to_lds: bool = True
    lds_swizzle: bool = True
    ping_pong: bool = False
    mfma_m: Optional[int] = None

    VALID_GQA_PACK = ("auto", "on", "off")
    VALID_CAUSAL_SCHEDULES = ("naive", "xcd_head_balanced", "zig_zag")
    VALID_LDS_MODES = ("auto", "kv", "k_only", "v_only", "none")

    def __post_init__(self) -> None:
        for name, val in (
            ("block_m", self.block_m),
            ("block_n", self.block_n),
            ("waves_m", self.waves_m),
            ("waves_n", self.waves_n),
            ("waves_d", self.waves_d),
            ("wgs_per_cu", self.wgs_per_cu),
            ("num_stages", self.num_stages),
            ("k_unroll", self.k_unroll if self.k_unroll is not None else 1),
            ("split_kv", self.split_kv),
        ):
            if val <= 0:
                raise ValueError(f"{name} must be positive, got {val}")
        if self.gqa_pack not in self.VALID_GQA_PACK:
            raise ValueError(f"gqa_pack must be one of {self.VALID_GQA_PACK}")
        if self.causal_schedule not in self.VALID_CAUSAL_SCHEDULES:
            raise ValueError(f"causal_schedule must be one of {self.VALID_CAUSAL_SCHEDULES}")
        if self.lds_mode not in self.VALID_LDS_MODES:
            raise ValueError(f"lds_mode must be one of {self.VALID_LDS_MODES}")

    @property
    def waves_per_wg(self) -> int:
        return self.waves_m * self.waves_n * self.waves_d

    def resolve_kv_lds(self, k_bytes: float, v_bytes: float) -> tuple[bool, bool, str]:
        """Return (k_uses_lds, v_uses_lds, resolved_mode)."""
        k_on, v_on = k_bytes > 0.0, v_bytes > 0.0
        if self.lds_mode == "kv":
            k_lds, v_lds = k_on, v_on
        elif self.lds_mode == "k_only":
            k_lds, v_lds = k_on, False
        elif self.lds_mode == "v_only":
            k_lds, v_lds = False, v_on
        elif self.lds_mode == "none":
            k_lds, v_lds = False, False
        else:  # "auto": K/V use LDS only when shared across waves_m > 1
            shared = self.waves_m > 1
            k_lds, v_lds = shared and k_on, shared and v_on

        if k_lds and v_lds:
            mode = "kv"
        elif k_lds:
            mode = "k_only"
        elif v_lds:
            mode = "v_only"
        else:
            mode = "none"
        return k_lds, v_lds, mode

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["waves_per_wg"] = self.waves_per_wg
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AttentionKernelConfig":
        valid = {
            "block_m", "block_n", "waves_m", "waves_n", "waves_d", "wgs_per_cu",
            "num_stages", "k_unroll", "split_kv", "gqa_pack", "q_in_vgpr",
            "causal_schedule", "lds_mode", "direct_to_lds", "lds_swizzle",
            "ping_pong", "mfma_m",
        }
        return cls(**{k: v for k, v in data.items() if k in valid})

