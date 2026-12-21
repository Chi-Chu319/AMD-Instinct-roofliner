# Hardware Specification Schema (`specs/`)

Hardware specifications live as JSON files in `specs/`. Variant SKUs can inherit from a base architecture using `"extends": "<base_name>"`, which recursively deep-merges overrides onto the parent spec.

## Available Specs

| Spec Name | SKU | Arch Family | CUs | XCDs | LDS / CU | L2 / XCD | L3 (MALL) | HBM BW |
|---|---|---|---|---|---|---|---|---|
| `gfx942` | MI300X | CDNA3 | 304 | 8 | 64 KB (32 banks) | 4 MB | 256 MB | 5.3 TB/s |
| `gfx942_mi308x` | MI308X | CDNA3 | 80 | 4 | 64 KB (32 banks) | 4 MB | 128 MB | 4.0 TB/s |
| `gfx950` | MI355X | CDNA4 | 256 | 8 | 160 KB (64 banks) | 4 MB | 256 MB | 8.0 TB/s |
| `gfx950_mi350x` | MI350X | CDNA4 | 256 | 8 | 160 KB (64 banks) | 4 MB | 256 MB | 8.0 TB/s |

## Field Reference

- `name`, `sku`, `arch_family`, `description`: Metadata identifiers, not capability switches.
- `native_mixed_mfma_dtypes`: Optional group of mutually compatible GEMM operand/compute types. MX storage uses the corresponding base type for this check.
- `max_threads_per_wg`: Workgroup thread limit, separate from resident waves per CU.
- `reduction_launch_us`: Estimated additional launch cost for a separate split reduction, in microseconds. Calibrate for the runtime in use.
- `extends` *(optional)*: Parent spec name to inherit from.
- `wavefront_size`: Lanes per wave (`64` on CDNA3/CDNA4).
- `num_cus`, `num_xcds`, `simds_per_cu`: Compute topology. `cus_per_xcd` is automatically derived as `num_cus // num_xcds`.
- `clock_ghz`: Boost/reference GPU clock frequency in GHz.
- `mem`:
  - `type`, `capacity_gb`
  - `bandwidth_bytes_per_sec`: Documented peak HBM bandwidth in bytes/sec.
  - `sustained_bw_ratio` *(optional, default 1)*: Measured streaming bandwidth divided by peak, in `(0, 1]`. Used for predictions, split traffic and the achievable ridge, not the ideal roof.
  - `miss_bw_ratio`: Additional multiplier on sustained bandwidth for duplicated data spilling to HBM only.
  - `vgpr_load_bytes_per_lane`, `issue_cycles_per_wave`: Vector VMEM load width and issue cost per SIMD.
  - `latency_ns`: Approximate round-trip HBM load latency. The loader converts nanoseconds to `latency_cycles` using the final SKU clock. Explicit cycle overrides are also supported.
- `cache`:
  - `l1_bytes_per_cu`: Per-CU vector L1 cache size in bytes.
  - `l2_bytes_per_xcd`: Private L2 slice per XCD in bytes (`l2_total_bytes` is derived).
  - `l2_bandwidth_bytes_per_sec`, `l2_latency_ns`: Aggregate L2 bandwidth and latency (same cycle conversion as HBM).
  - `l3_bytes`: Chip-wide MALL / Infinity Cache size in bytes.
  - `l3_bandwidth_bytes_per_sec`, `l3_latency_ns`: Aggregate L3/MALL bandwidth and latency.
  - `cache_line_bytes`: Cache line width in bytes (`128`).
- `lds`:
  - `size_bytes`: Per-CU LDS capacity in bytes.
  - `banks`, `bank_width_bytes`: Bank geometry (`32 × 4B` on CDNA3, `64 × 4B` on CDNA4).
  - `bytes_per_cycle_per_cu`: Peak conflict-free LDS bandwidth per CU per cycle.
  - `latency_cycles`: Approximate LDS read latency in cycles.
  - `supports_direct_to_lds`: Whether hardware supports `buffer_load_lds` bypassing VGPRs.
  - `direct_to_lds_bytes_per_lane`: Transfer width per lane for direct-to-LDS loads (`4` on CDNA3 `buffer_load_dword`, `16` on CDNA4 `buffer_load_dwordx4`).
- `registers`:
  - `vgpr_per_simd`: Total unified register file size per SIMD (`512` on CDNA3/CDNA4).
  - `max_vgpr_per_wave`, `max_agpr_per_wave`: Per-wave architected caps (`256` each).
  - `unified_vgpr_agpr_pool`: Whether VGPRs and AGPRs share the per-SIMD pool (`true` on CDNA3/4).
  - `sgpr_per_simd`, `max_waves_per_simd`, `max_wgs_per_cu`, `allocation_granularity`.
- `valu`:
  - `ops_per_cycle_per_cu`: Peak 32-bit scalar VALU ops per cycle per CU (`64` on CDNA3/CDNA4: 4 SIMDs × 16 lanes/cycle).
  - `packed_ops_per_cycle_per_cu`: Peak packed 2× VALU elements per cycle per CU (`128` on CDNA3/CDNA4).
  - `exp_ops_per_cycle_per_cu`: Peak transcendental `v_exp_f32` ops per cycle per CU (`16` on CDNA3 `gfx942`, doubled to `32` on CDNA4 `gfx950`).
  - `issue_cycles_per_wave`: Cycles to issue a wave64 VALU op on a SIMD (`4`).
  - `default_overhead_cycles_per_k_tile`: Base loop/pointer VALU overhead per wave per K-tile.
- `dtypes.<dtype>`:
  - `bytes`: Storage size per input element (e.g., `0.5` for `fp4`, `0.75` for `fp6`, `1` for `fp8`, `2` for `bf16`).
  - `acc_bytes`: Accumulator element size (`4` for FP32, `8` for FP64).
  - `tflops`: Dense peak matrix throughput in TFLOPS (or `tops` for integer). When omitted, or when a variant changes CU count, SIMD count, clock or that type's instruction list without restating the peak, the loader uses the fastest shape's `2*m*n*k/cycles` times SIMDs per CU, CUs and GHz divided by 1000. Explicit SKU peaks take precedence.
  - `mfma`: List of supported MFMA shapes `{"m", "n", "k", "cycles"}` where `cycles` is the issue latency per wave on one SIMD.
  - `scaled_mfma` *(optional)*: Alternative instruction list for MX computation, with the same shape fields. It shares the base dtype's throughput and accumulator size. Override this list, not `mfma`, to restrict scaled instructions on an inherited SKU.

## MX instruction selection

`mxfp8`, `mxfp6` and `mxfp4` select the corresponding base compute class
and its `scaled_mfma` list. This applies to an explicit MX compute dtype or
an MX input with FP8/FP6/FP4 compute. An MX output alone does not select
scaled instructions. A BF16 compute path with MX weights still models
conversion to BF16. Hardware without the requested scaled list reports an
error rather than substituting an ordinary instruction.

On gfx950 the scaled shapes are `16x16x128` and `32x32x64`. The listed
cycles model the throughput class, not measured instruction latency.
For example, MXFP8 × MXFP4 uses FP8 throughput (32 and 64 cycles respectively)
while MXFP4 × MXFP4 uses FP4 throughput (16 and 32 cycles). Storage costs
remain per operand, with one E8M0 byte per 32 values for MX inputs.
Both `analyze` and `optimize` check the full per-wave M/N/K tuple, not
just block K. The JSON `scaled_mfma` flag appears in `roofline` and
`step1_regime` respectively.

## Adding a New Variant SKU

Create `specs/<name>.json` with `"extends": "gfx942"` (or `"gfx950"`) and override only the fields that differ:

```json
{
    "extends": "gfx942",
    "name": "gfx942_custom",
    "sku": "Custom-SKU",
    "num_cus": 160,
    "num_xcds": 4
}
```
