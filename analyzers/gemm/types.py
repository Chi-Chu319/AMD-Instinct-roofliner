"""Core typed input models for GEMM / MoE analysis and optimization."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass
class ProblemSpec:
    """Problem dimensions and workload characteristics (Dense GEMM or MoE).

    In dense GEMM mode (`num_experts == 1`, `top_k == 1`), computes C[M, N] = A[M, K] @ B[K, N].
    In MoE mode (`num_experts > 1`), `M` represents the number of input tokens;
    each token is routed to `top_k` of `num_experts` experts, so total routed
    token-expert pairs are `M * top_k`, and each expert owns an independent
    weight matrix B_e[K, N].
    """

    M: int
    N: int
    K: int
    dtype: str = "bf16"
    a_dtype: Optional[str] = None
    b_dtype: Optional[str] = None
    mfma_dtype: Optional[str] = None
    out_dtype: Optional[str] = None
    num_experts: int = 1
    top_k: int = 1
    shared_experts: int = 0  # DeepSeek/Qwen-style always-active shared experts (each sees all M tokens)
    load_imbalance: float = 1.0
    valu_ops_mk: float = 0.0  # Hot-loop VALU ops per element of A (BM x BK) per K-tile
    valu_ops_nk: float = 0.0  # Hot-loop VALU ops per element of B (BN x BK) per K-tile
    valu_ops_mn: float = 0.0  # Hot-loop VALU ops per element of C/acc (BM x BN) per K-tile

    def __post_init__(self) -> None:
        if self.M <= 0 or self.N <= 0 or self.K <= 0:
            raise ValueError(f"M, N, K must be positive, got ({self.M}, {self.N}, {self.K})")
        if self.num_experts <= 0:
            raise ValueError(f"num_experts must be >= 1, got {self.num_experts}")
        if self.top_k <= 0 or self.top_k > self.num_experts:
            raise ValueError(
                f"top_k must satisfy 1 <= top_k <= num_experts, got top_k={self.top_k}, E={self.num_experts}"
            )
        if self.shared_experts < 0:
            raise ValueError(f"shared_experts must be >= 0, got {self.shared_experts}")
        if self.load_imbalance < 1.0:
            raise ValueError(f"load_imbalance must be >= 1.0, got {self.load_imbalance}")
        for name, val in (
            ("valu_ops_mk", self.valu_ops_mk),
            ("valu_ops_nk", self.valu_ops_nk),
            ("valu_ops_mn", self.valu_ops_mn),
        ):
            if val < 0:
                raise ValueError(f"{name} must be >= 0, got {val}")
        # Default a_dtype / b_dtype to dtype when not explicitly specified
        if self.a_dtype is None:
            self.a_dtype = self.dtype
        if self.b_dtype is None:
            self.b_dtype = self.dtype

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 1 or self.shared_experts > 0

    @property
    def routed_only_tokens(self) -> int:
        return self.M * self.top_k

    @property
    def shared_only_tokens(self) -> int:
        return self.M * self.shared_experts

    @property
    def total_routed_tokens(self) -> int:
        """Total token-expert assignments (routed + shared)."""
        return self.routed_only_tokens + self.shared_only_tokens

    @property
    def active_routed_experts(self) -> int:
        if self.num_experts <= 1:
            return 1
        return min(self.num_experts, self.routed_only_tokens)

    @property
    def active_experts(self) -> int:
        return self.active_routed_experts + self.shared_experts

    @property
    def avg_m_per_routed_expert(self) -> float:
        return self.routed_only_tokens / self.active_routed_experts

    @property
    def avg_m_per_active_expert(self) -> float:
        return self.total_routed_tokens / self.active_experts

    @property
    def hottest_m_per_expert(self) -> float:
        routed_hot = min(float(self.M), self.avg_m_per_routed_expert * self.load_imbalance)
        return max(routed_hot, float(self.M)) if self.shared_experts > 0 else routed_hot

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["is_moe"] = self.is_moe
        data["active_routed_experts"] = self.active_routed_experts
        data["active_experts"] = self.active_experts
        data["avg_m_per_routed_expert"] = round(self.avg_m_per_routed_expert, 2)
        data["avg_m_per_active_expert"] = round(self.avg_m_per_active_expert, 2)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProblemSpec":
        valid_fields = {
            "M",
            "N",
            "K",
            "dtype",
            "a_dtype",
            "b_dtype",
            "mfma_dtype",
            "out_dtype",
            "num_experts",
            "top_k",
            "shared_experts",
            "load_imbalance",
            "valu_ops_mk",
            "valu_ops_nk",
            "valu_ops_mn",
        }
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


@dataclass
class KernelConfig:
    """ASM-level GEMM/MoE kernel hyperparameter configuration."""

    block_m: int
    block_n: int
    block_k: int
    waves_m: int = 2
    waves_n: int = 2
    waves_k: int = 1       # In-WG wave Split-K (reduces K slices in LDS, zero HBM Split-K traffic)
    wgs_per_cu: int = 1
    num_stages: int = 2
    k_unroll: int = 2
    ksplit: int = 1
    pid_traversal: str = "xcd_chunked"
    group_size_m: int = 8  # Window height W in HipKittens Algorithm 1
    chunk_size: int = 32   # Per-XCD chunk size C in HipKittens Algorithm 1
    lds_mode: str = "auto"  # "auto" | "both" | "a_only" | "b_only" | "none"
    direct_to_lds: bool = True
    lds_swizzle: bool = True
    ping_pong: bool = False
    mfma_m: Optional[int] = None

    VALID_TRAVERSALS = ("row_major", "col_major", "swizzle_m", "xcd_chunked")
    VALID_LDS_MODES = ("auto", "both", "a_only", "b_only", "none")

    def __post_init__(self) -> None:
        for name, val in (
            ("block_m", self.block_m),
            ("block_n", self.block_n),
            ("block_k", self.block_k),
            ("waves_m", self.waves_m),
            ("waves_n", self.waves_n),
            ("waves_k", self.waves_k),
            ("wgs_per_cu", self.wgs_per_cu),
            ("num_stages", self.num_stages),
            ("k_unroll", self.k_unroll),
            ("ksplit", self.ksplit),
            ("group_size_m", self.group_size_m),
            ("chunk_size", self.chunk_size),
        ):
            if val <= 0:
                raise ValueError(f"{name} must be positive, got {val}")
        if self.pid_traversal not in self.VALID_TRAVERSALS:
            raise ValueError(
                f"pid_traversal must be one of {self.VALID_TRAVERSALS}, got '{self.pid_traversal}'"
            )
        if self.lds_mode not in self.VALID_LDS_MODES:
            raise ValueError(
                f"lds_mode must be one of {self.VALID_LDS_MODES}, got '{self.lds_mode}'"
            )

    @property
    def waves_per_wg(self) -> int:
        return self.waves_m * self.waves_n * self.waves_k

    def resolve_lds_operands(self) -> tuple[bool, bool, str]:
        """Return (a_uses_lds, b_uses_lds, resolved_mode).

        In 'auto' mode, an operand only uses LDS when shared across multiple waves
        (A is shared across waves_n waves; B is shared across waves_m waves).
        """
        if self.lds_mode == "both":
            return True, True, "both"
        if self.lds_mode == "a_only":
            return True, False, "a_only"
        if self.lds_mode == "b_only":
            return False, True, "b_only"
        if self.lds_mode == "none":
            return False, False, "none"
        # "auto": bypass LDS when there is zero inter-wave sharing
        a_lds = self.waves_n > 1
        b_lds = self.waves_m > 1
        if a_lds and b_lds:
            return True, True, "both"
        if a_lds:
            return True, False, "a_only"
        if b_lds:
            return False, True, "b_only"
        return False, False, "none"

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["waves_per_wg"] = self.waves_per_wg
        _, _, resolved_lds = self.resolve_lds_operands()
        data["resolved_lds_mode"] = resolved_lds
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KernelConfig":
        valid_fields = {
            "block_m",
            "block_n",
            "block_k",
            "waves_m",
            "waves_n",
            "waves_k",
            "wgs_per_cu",
            "num_stages",
            "k_unroll",
            "ksplit",
            "pid_traversal",
            "group_size_m",
            "chunk_size",
            "lds_mode",
            "direct_to_lds",
            "lds_swizzle",
            "ping_pong",
            "mfma_m",
        }
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)
