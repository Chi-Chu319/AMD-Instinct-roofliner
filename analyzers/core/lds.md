# LDS Capacity, Selective Bypass & Bank Asymmetry (`analyzers/core/lds.md`)

This module models Local Data Share (LDS) as the **intra-CU / cross-wave sharing tier** of the memory hierarchy on CDNA3 (`gfx942`) and CDNA4 (`gfx950`).

## Hardware Comparison (Including HipKittens Appendix D.2 Bank Asymmetry)

| Spec | `gfx942` (MI300X) | `gfx950` (MI350X/MI355X) |
|---|---|---|
| LDS Capacity / CU | **64 KB** | **160 KB** (2.5× larger) |
| Read Banks (`ds_read_b128` / `b64`) | **32 banks × 4B** (128 B/cyc/CU) | **64 banks × 4B** (256 B/cyc/CU) |
| Write Banks (`ds_write_b64`) | **32 banks × 4B** (128 B/cyc/CU) | **32 banks × 4B** (128 B/cyc/CU) |
| Direct-to-LDS (`buffer_load_lds`) | Supported | Supported |

## Selective LDS Bypass (`lds_mode`)

LDS exists to absorb **inter-wave data duplication** inside a workgroup:
- **A** is shared across `waves_n` waves.
- **B** is shared across `waves_m` waves.

When an operand has **zero inter-wave sharing** (typical in **decode / skinny-M GEMM** and **MoE** with `waves_m=1, waves_n=4`), routing it through LDS wastes LDS capacity, DS cycles, and `s_barrier` overhead for **0× reuse**:

| `lds_mode` | Behavior |
|---|---|
| `auto` *(default)* | Bypasses LDS for any operand with sharing = 1× (`waves_m=1` → `a_only`; `waves_n=1` → `b_only`; `1×1` → `none`; `2×4` → `both`). |
| `both` / `a_only` / `b_only` / `none` | Explicit override (e.g., force `both` if LDS is needed for global-load layout transposing). |

## Bank Conflicts & Read Amplification

- **Bank conflicts**: Unswizzled power-of-two row strides cause **1.25×–2.0×** bank-conflict stalls. Enable `lds_swizzle=True` (XOR swizzle or row padding).
- **Read amplification**: For operands routed through LDS, total LDS reads = $`W_N \cdot \text{TileA} + W_M \cdot \text{TileB}`$. Balanced wave splits (`2×2`, `2×4`, `4×2`) minimize DS pressure.

