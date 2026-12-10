# Attention Forward-Pass Analysis Engine (`analyzers/attention/`)

ASM-level forward-pass FlashAttention roofline model for AMD CDNA3 (`gfx942`) and CDNA4 (`gfx950`) GPUs, sharing hardware primitives from `analyzers/core/`.

## Supported Attention Variants

- **MHA / GQA / MQA**: Enforces `num_q_heads % num_kv_heads == 0` (`gqa_ratio = Hq / Hkv`). Automatically packs up to `gqa_ratio` Q-heads into `block_m` when `seqlen_q < block_m` (`gqa_pack="auto"`).
- **Cross-Attention / Decode / Chunked Prefill**: `seqlen_q` and `seqlen_kv` are independent.
- **Causal Attention & XCD-per-Head Load Balancing**:
  - Bottom-right aligned causal mask computes exact active fraction (e.g., `~0.5` for self-attention prefill, `1.0` for `Sq=1` decode).
  - `causal_schedule="xcd_head_balanced"` assigns balanced KV head(s) per XCD so every XCD runs the exact same causal work distribution (eliminating up to `2×` causal tail stragglers seen under `naive` scheduling) while keeping each head's KV tiles hot inside that XCD's 4 MB L2.
- **MLA / Shared-KV Simulation (`v_dtype="none"`)**:
  - Setting `--v-dtype none` sets `V` storage to **0 bytes** across HBM, L3/MALL, L2, LDS, and VMEM while keeping full `P @ V` MFMA compute at `head_dim` (e.g., DeepSeek-style `Hq=128, Hkv=1, D=576, v_dtype=none`!).
- **Online Softmax VALU Model (`--softmax-exp on|off`)**:
  - `--softmax-exp on` *(default)*: Models CDNA's hardware `v_exp_f32` throughput (**16 ops/cycle/CU** on CDNA3 `gfx942`, **32 ops/cycle/CU** on CDNA4 `gfx950`) on $`B_M \times B_N`$ scores plus packed-FP32 softmax vector ops (`2.5` ops/score + `0.5` ops/`O`-elem at **64 ops/cycle/CU**), plus any additive `--valu-ops-qk/pv/o`.
  - `--softmax-exp off`: Disables the hardware `exp` and softmax presets (`exp2_cycles = 0`) so VALU is driven purely by user-specified `--valu-ops-qk`, `--valu-ops-pv`, and `--valu-ops-o` (e.g., modeling Schraudolph / `v_pk_fma_f32` fast-exp emulation directly on the 64 ops/cycle/CU VALU pipe).

## Key Equations

```math
\text{FLOPs}_{\text{attn}} = 4 \cdot B \cdot H_q \cdot S_q \cdot S_{kv} \cdot D \cdot f_{\text{causal}}
```

```math
\text{AI}_{\text{tile}} = \frac{4 B_M B_N D}{B_N D (b_K + b_V)} = \frac{4 B_M}{b_K + b_V}
```

- When `v_dtype="none"`, $`b_V = 0`$, doubling tile arithmetic intensity and halving KV HBM/LDS traffic.
- When `waves_m == 1` (`lds_mode="auto"`), `K` and `V` bypass LDS and prefetch directly into VGPRs (`num_stages`), while `q_in_vgpr=False` moves `Q` to static LDS for huge `head_dim` (e.g., MLA `D=576`).
