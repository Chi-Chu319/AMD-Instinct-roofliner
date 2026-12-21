"""Core typed input models for GEMM / MoE analysis and optimization."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from random import Random
from typing import Any, Dict, Optional, Tuple

from utils import align_up, cdiv


@dataclass(frozen=True)
class MTileWork:
    """Work per M traversal, before replication across N tiles and K splits."""

    tiles: int
    issued_rows: int
    loaded_rows: int
    max_loaded_rows: int
    # (issued rows per tile, number of such tiles)
    histogram: Tuple[Tuple[int, int], ...]

    @property
    def mean_issued(self) -> float:
        return self.issued_rows / self.tiles

    @property
    def mean_loaded(self) -> float:
        return self.loaded_rows / self.tiles


@lru_cache(maxsize=256)
def _m_tile_work(counts: Tuple[int, ...], block_m: int, sorted_moe: bool) -> MTileWork:
    """Round each expert's last tile independently, without materializing the grid."""
    if not sorted_moe:
        tiles = sum(cdiv(n, block_m) for n in counts)
        return MTileWork(tiles, tiles * block_m, sum(counts), min(block_m, max(counts)),
                         ((block_m, tiles),))

    hist = Counter()
    for n in counts:
        full, tail = divmod(n, block_m)
        if full:
            hist[block_m] += full
        if tail:
            hist[min(block_m, align_up(tail, 16))] += 1
    rows = sum(height * count for height, count in hist.items())
    return MTileWork(sum(hist.values()), rows, rows, max(hist), tuple(sorted(hist.items())))


@lru_cache(maxsize=128)
def _random_expert_counts(tokens: int, experts: int, top_k: int) -> Tuple[int, ...]:
    """Representative binomial quantiles for independent uniform top-k routing.

    Start at the mode to avoid underflow on long contexts. Sample the marginal
    distribution, not token IDs, and preserve the exact assignment budget.
    """
    if top_k == experts:
        return (tokens,) * experts
    p = top_k / experts
    mode = int((tokens + 1) * p)
    weights = {mode: 1.0}
    for x in range(mode, 0, -1):
        weights[x - 1] = weights[x] * x * (1 - p) / ((tokens - x + 1) * p)
        if weights[x - 1] < 1e-14:
            break
    for x in range(mode, tokens):
        weights[x + 1] = weights[x] * (tokens - x) * p / ((x + 1) * (1 - p))
        if weights[x + 1] < 1e-14:
            break

    total = sum(weights.values())
    cumulative = 0.0
    counts = []
    for x in sorted(weights):
        cumulative += weights[x]
        counts.extend([x] * (round(experts * cumulative / total) - len(counts)))
    # Avoid clustering all the hottest experts in the first dispatch window.
    Random(0).shuffle(counts)
    delta = tokens * top_k - sum(counts)
    for i, count in enumerate(counts):
        if delta == 0:
            break
        if delta > 0 and 0 < count < tokens:
            counts[i] += 1
            delta -= 1
        elif delta < 0 and count > 1:
            counts[i] -= 1
            delta += 1
    # A very small expert population may have only endpoints in the sample.
    if delta:
        for i, count in enumerate(counts):
            change = min(tokens - count, max(-count, delta))
            counts[i] += change
            delta -= change
            if not delta:
                break
    return tuple(c for c in counts if c)


@dataclass
class ProblemSpec:
    """Problem dimensions and workload characteristics (Dense GEMM or MoE).

    Supports standard dense GEMM, uniform/balanced MoE, and sorted-expert Prefill MoE
    (`moe_sorted=True`, `moe_routing`, `expert_token_counts`, `moe_stage`).
    """

    VALID_MOE_ROUTINGS = ("uniform", "coupon_collector", "zipf", "custom")
    VALID_MOE_STAGES = ("standard", "gate_up_swiglu", "down", "down_reduce")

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
    moe_sorted: bool = False
    moe_routing: str = "uniform"
    zipf_alpha: float = 1.0
    expert_token_counts: Optional[Tuple[int, ...]] = None
    moe_stage: str = "standard"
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
        if self.moe_routing not in self.VALID_MOE_ROUTINGS:
            raise ValueError(f"Invalid moe_routing '{self.moe_routing}'. Choose from {self.VALID_MOE_ROUTINGS}")
        if self.moe_stage not in self.VALID_MOE_STAGES:
            raise ValueError(f"Invalid moe_stage '{self.moe_stage}'. Choose from {self.VALID_MOE_STAGES}")
        if self.moe_stage == "gate_up_swiglu" and self.N % 2:
            raise ValueError("gate_up_swiglu requires even N for paired gate/up columns")
        if self.zipf_alpha < 0.0:
            raise ValueError(f"zipf_alpha must be >= 0, got {self.zipf_alpha}")
        if self.moe_routing == "custom" and self.expert_token_counts is None:
            raise ValueError("custom routing requires expert_token_counts")
        if self.expert_token_counts is not None:
            self.expert_token_counts = tuple(self.expert_token_counts)
            if len(self.expert_token_counts) > self.num_experts or any(
                not isinstance(c, int) or not 0 <= c <= self.M for c in self.expert_token_counts
            ):
                raise ValueError("Expected at most num_experts integer counts in [0, M]")
            if sum(self.expert_token_counts) != self.M * self.top_k:
                raise ValueError("expert_token_counts must sum to M * top_k (excluding shared experts)")
            self.moe_routing = "custom"
            self.moe_sorted = True
        for name, val in (
            ("valu_ops_mk", self.valu_ops_mk),
            ("valu_ops_nk", self.valu_ops_nk),
            ("valu_ops_mn", self.valu_ops_mn),
        ):
            if val < 0:
                raise ValueError(f"{name} must be >= 0, got {val}")
        if self.a_dtype is None:
            self.a_dtype = self.dtype
        if self.b_dtype is None:
            self.b_dtype = self.dtype

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 1 or self.shared_experts > 0

    @property
    def is_sorted_moe(self) -> bool:
        return self.is_moe and self.moe_sorted

    def m_tile_work(self, block_m: int) -> MTileWork:
        """Sorted prefill uses 16-row bodies; other paths mask A and compute full tiles."""
        counts = self.resolve_routed_expert_tokens() + (self.M,) * self.shared_experts
        return _m_tile_work(counts, block_m, self.is_sorted_moe)

    def resolve_routed_expert_tokens(self) -> Tuple[int, ...]:
        """Return positive routed counts in dispatch order, excluding shared experts."""
        if self.expert_token_counts is not None:
            return tuple(c for c in self.expert_token_counts if c > 0)

        total_pairs = self.M * self.top_k
        e_total = self.num_experts
        if e_total <= 1:
            return (total_pairs,)

        if self.moe_routing == "coupon_collector":
            return _random_expert_counts(self.M, e_total, self.top_k)

        if self.moe_routing == "zipf":
            weights = [1.0 / ((i + 1) ** self.zipf_alpha) for i in range(e_total)]
            w_sum = sum(weights)
            raw = [min(self.M, int(round(total_pairs * w / w_sum))) for w in weights]
            diff = total_pairs - sum(raw)
            idx = 0
            while diff > 0 and idx < e_total:
                add = min(diff, self.M - raw[idx])
                raw[idx] += add
                diff -= add
                idx += 1
            idx = e_total - 1
            while diff < 0 and idx >= 0:
                sub = min(-diff, raw[idx])
                raw[idx] -= sub
                diff += sub
                idx -= 1
            active = tuple(sorted((c for c in raw if c > 0), reverse=True))
            return active if active else (total_pairs,)

        e_act = min(e_total, total_pairs)
        q, rem = divmod(total_pairs, e_act)
        return tuple([q + 1] * rem + [q] * (e_act - rem))

    def routed_m_tile_counts(self, block_m: int) -> Tuple[int, ...]:
        """Exact M-tile count per active routed expert."""
        return tuple(cdiv(tok, block_m) for tok in self.resolve_routed_expert_tokens())

    def build_sorted_tile_expert_ids(self, block_m: int, include_shared: bool = True) -> Tuple[int, ...]:
        """Build concatenated `expert_id` array indexed by sorted M-tile (routed + optional shared)."""
        routed_tiles = self.routed_m_tile_counts(block_m)
        ids = []
        for e_idx, m_tiles in enumerate(routed_tiles):
            ids.extend([e_idx] * m_tiles)
        if include_shared and self.shared_experts > 0:
            base = len(routed_tiles)
            sh_tiles = cdiv(self.M, block_m)
            for s_idx in range(self.shared_experts):
                ids.extend([base + s_idx] * sh_tiles)
        return tuple(ids)

    @property
    def routed_only_tokens(self) -> int:
        if self.expert_token_counts is not None:
            return sum(self.expert_token_counts)
        return self.M * self.top_k

    @property
    def shared_only_tokens(self) -> int:
        return self.M * self.shared_experts

    @property
    def total_routed_tokens(self) -> int:
        """Total token-expert assignments (routed + shared)."""
        return self.routed_only_tokens + self.shared_only_tokens

    @property
    def input_rows(self) -> int:
        """Down projection consumes a different intermediate for each assignment."""
        return self.total_routed_tokens if self.moe_stage in ("down", "down_reduce") else self.M

    @property
    def output_elements(self) -> int:
        if self.moe_stage == "down_reduce":
            return self.M * self.N
        columns = self.N // 2 if self.moe_stage == "gate_up_swiglu" else self.N
        return self.total_routed_tokens * columns

    @property
    def active_routed_experts(self) -> int:
        if self.num_experts <= 1:
            return 1
        if self.expert_token_counts is not None or self.moe_routing != "uniform":
            return len(self.resolve_routed_expert_tokens())
        return min(self.num_experts, self.routed_only_tokens)

    @property
    def active_experts(self) -> int:
        return self.active_routed_experts + self.shared_experts

    @property
    def avg_m_per_routed_expert(self) -> float:
        return self.routed_only_tokens / max(1, self.active_routed_experts)

    @property
    def avg_m_per_active_expert(self) -> float:
        return self.total_routed_tokens / max(1, self.active_experts)

    @property
    def hottest_m_per_expert(self) -> float:
        if self.expert_token_counts is not None or self.moe_routing != "uniform":
            routed_hot = float(max(self.resolve_routed_expert_tokens()))
        else:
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
            "M", "N", "K", "dtype", "a_dtype", "b_dtype", "mfma_dtype", "out_dtype",
            "num_experts", "top_k", "shared_experts", "load_imbalance",
            "moe_sorted", "moe_routing", "zipf_alpha", "expert_token_counts", "moe_stage",
            "valu_ops_mk", "valu_ops_nk", "valu_ops_mn",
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
    k_unroll: Optional[int] = None  # Deprecated manual LDS fragment override (1 or >=2).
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
            ("k_unroll", self.k_unroll if self.k_unroll is not None else 1),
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
