# VGPR / AGPR Register Pressure & Occupancy (`analyzers/core/registers.md`)

This module models the CDNA3 (`gfx942`) and CDNA4 (`gfx950`) register file at the ASM level, accounting for the **unified VGPR + AGPR pool** per SIMD.

## Hardware Architecture (CDNA3 / CDNA4)

- Each CU has **4 SIMDs**, and each SIMD owns a **512-register unified pool** shared between architectural **VGPRs** and **AGPRs** (Matrix Accumulator registers).
- A single wave64 can address at most **256 VGPRs** and **256 AGPRs** (each 32-bit register across 64 lanes holds **256 bytes**).
- Allocation occurs in blocks of `allocation_granularity` (4 registers).

## Register Breakdown per Wave

1. **Accumulator AGPRs** (live for the entire K-loop):
   ```math
   \text{AGPR}_{\text{acc}} = \left\lceil \frac{(B_M / W_M) \cdot (B_N / W_N) \cdot b_{\text{acc}}}{256} \right\rceil
   ```
   - Example: $256 \times 256$ tile with $2\times 4 = 8$ waves/WG → each wave owns $128 \times 64$ FP32 accumulators = **128 AGPRs**.
   - Example: $256 \times 256$ tile with $2\times 2 = 4$ waves/WG → each wave owns $128 \times 128$ FP32 accumulators = **256 AGPRs** (hits the per-wave cap!).

2. **A & B Operand VGPRs**:
   - For LDS inputs each wave holds fragments of size `mfma.k`. A bypassed input instead holds its current wave tile plus `num_stages - 1` prefetched storage tiles. Conversions use the wider of storage and compute sizes for active fragments; native mixed operands stay packed.
   - Automatic fragment buffering only considers LDS inputs with another MFMA step in the same reduction. The exposure heuristic compares LDS latency to a quarter of the MFMA work per step across resident SIMD batches. A second buffer must fit both the per-wave VGPR limit and per-SIMD budget at target residency. Attention checks QK and PV eligibility separately. Neither choice doubles accumulators.
   - `registers.fragment_buffering` reports aligned VGPR costs and the selected buffers. The optional legacy `k_unroll` input forces single (`1`) or requests double (`>=2`) for eligible inputs; an explicit request may make a tile infeasible. It does not change the number of outer K iterations.

3. **Global-to-LDS Staging VGPRs**:
   - **Without `direct_to_lds`**: VMEM loads land in VGPRs before `ds_write`, adding $`\lceil \frac{(B_M + B_N) B_K b_{\text{in}}}{256 \cdot W} \rceil`$ VGPRs per wave — often causing register spills for large tiles.
   - **With `direct_to_lds` (`buffer_load_lds`)**: Global memory writes straight to LDS, saving **all** staging VGPRs!

4. **Occupancy Bound**:
   ```math
   \text{max waves/SIMD} = \left\lfloor \frac{512}{\text{VGPR}_{\text{wave}} + \text{AGPR}_{\text{wave}}} \right\rfloor
   ```
   ```math
   \text{max WGs/CU} = \left\lfloor \frac{4 \cdot (\text{max waves/SIMD})}{W_M \cdot W_N \cdot W_K} \right\rfloor
   ```

## Tuning Guidance for Agents

- **AGPR overflow (>256)** → Increase `waves_m × waves_n` (e.g., from `2×2` to `2×4` or `4×2`) or shrink `block_m × block_n`.
- **VGPR spill or low occupancy** → Check staging VGPRs and bypass queues. Try `direct_to_lds`, fewer global stages or smaller operand tiles.
- **Target occupancy rule of thumb**:
  - Compute-bound large tiles ($256 \times 256$): 1 WG/CU × 8 waves/WG (2 waves/SIMD → ≤256 total regs/wave) is often optimal with ping-pong.
  - Memory-bound / smaller tiles ($128 \times 128$ or $64 \times 128$): 2–4 WGs/CU (128–170 total regs/wave) helps hide HBM latency.
