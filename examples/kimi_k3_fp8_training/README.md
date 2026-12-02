# Kimi K3 FP8 pretraining in HIR: verified dataflows, modeling boundaries, and codegen requirements

This study uses TileFoundry HIR (`nvidia.b200_sxm` SM100 and `nvidia.h200_sxm` HSDP static models plus the reference evaluator) to design and audit low-precision **FP8 (blockwise / MXFP8) pretraining scaffolds** for **Kimi K3** against its technical report and the TorchTitan baseline.

It is organized into three parts:

1. **Part 1 — What is derived and proved better than baseline, plus forward/backward co-design**: bitwise-verified MXFP8 RCEIL + `SWIZZLE_32_4_4` dataflows that eliminate redundant global-memory round trips in TorchTitan's current path, alongside a three-way `W13 -> SiTU-GLU -> W2` forward/backward co-design bridging TorchTitan's MXFP8 path with Kimi K3's reported activation-recomputation and SonicMoE gradient rewrite.
2. **Part 2 — HIR modeling issues that make the remaining parts unreliable**: on-chip memory-pathway gaps (serialized TMA `ON_RETURN` completion, missing `smem -> tmem` `tcgen05` ops, missing CTA-cluster TMA multicast and OOB fill) and distributed/MoonEP features (`S * K` rank-balanced yet per-expert skewed dynamic routing, online redundant-expert migration, zero-copy RDMA buffer views, multi-stream shared-expert overlap, and P2P Muon shard fetches).
3. **Part 3 — Requirements derived for lowering and codegen**: concrete, falsifiable compiler requirements exercised by live probes in `probes.py` and `run.py`.

## Run the verification suite

From the repository root in an editable TileFoundry + NVIDIA target environment (`docs/develop.md`):

```bash
python -m examples.kimi_k3_fp8_training.run
python -m examples.kimi_k3_fp8_training.run --json /tmp/kimi_k3_fp8_summary.json
```

`run.py` requires only `torch`, `tilefoundry`, and `tilefoundry-nvidia` (no checkpoint download, GPU execution, or external `torchao` install). It verifies:

- **All 65,536 16-bit BF16 bit patterns** (finite, zero, subnormal, `+Inf`, `-Inf`, and `NaN`) through HIR `RowwiseMxfp8` against an independent IEEE-754 bit-level MXFP8 `RCEIL` + `SWIZZLE_32_4_4` oracle (`0` qdata or scale byte mismatches);
- **Part 1** static `gmem` read/write/peak reductions and `AllocationSummaryMetadata` persistent-parameter alias counts across `refill.py`, `activation_scales.py`, and `situ_codesign.py`, plus bitwise forward/backward parity across all three `SiTU-GLU` co-designs;
- **Part 2** TMA two-stage `fp8e4m3` (`SW128`) + `f8e8m0` ring staging, `"tmem"` capacity placement, generic `f8e8m0` cast vs. `RCEIL` counterexamples, and 2-step `2 x 2` HSDP master/momentum/refresh ownership;
- **Part 3** live lowering, autodiff, verifier, and CUDA codegen gap probes.

| File | Responsibility |
|---|---|
| `refill.py` | Part 1A: FSDP `32 x 32` MXFP8 weight refill (`TemporaryThenCopy` vs. `DirectDestination`) |
| `activation_scales.py` | Part 1B: `1 x 32` activation MXFP8 + `SWIZZLE_32_4_4` emission (`SeparateNaturalScale` vs. `DirectBlockedScale`) |
| `situ_codesign.py` | Part 1C: FP32 `SiTU-GLU` forward fusion and 3-way forward/backward save-vs-recompute co-design |
| `probes.py` | Parts 2 & 3: TMA/TMEM memory-pathway probes, `2 x 2` HSDP refresh probes, and compiler-gap triggers |
| `reference.py` | Independent IEEE-754 bit-level MXFP8 `RCEIL`, `SWIZZLE_32_4_4`, `SiTU-GLU` autograd, and HSDP oracles |
| `run.py` | Single-command numerical, alias, static-memory, and compiler-gap verification runner |

---

## Part 1. Derived Improvements Over Baseline and Forward/Backward Co-Design

### 1.1 Baselines and primary citations

Designing an honest Kimi K3 pretraining scaffold requires separating K3's **pretraining** architecture/infrastructure from its **post-training** QAT checkpoint, and comparing against the concrete **TorchTitan** training baseline:

1. **Kimi K3 Technical Report** ([*Kimi K3 Technical Report*, arXiv:2607.24653v2](https://arxiv.org/abs/2607.24653)):
   - **Architecture (Section 2)**: 93 layers (1 dense + 92 Stable LatentMoE layers; 69 KDA + 24 NoPE Gated-MLA layers), hidden size $D = 7168$, latent MoE width $\ell = 3584$, expert intermediate size $F = 3072$, $E = 896$ routed experts with top-$K = 16$ active and $N_s = 2$ full-width shared experts (2.8T total / 104B active parameters), plus 8-block Attention Residuals. Flash-attention output tiles remain **FP32 during training** (Section 2.1.2, citing [Qiu et al., 2025](https://arxiv.org/abs/2505.13426)).
   - **SiTU-GLU (Section 2.3.2, Eq. 7 & Appendix A)**: suppresses activation outliers in low-precision arithmetic via smooth caps on both branches ($\beta_1 = 4, \beta_2 = 25$, bounding $|\text{SiTU-GLU}| \le 100$):
     $$\text{SiTU-GLU}(x) = \left[\beta_1 \tanh\!\left(\frac{W_g x}{\beta_1}\right) \odot \sigma(W_g x)\right] \odot \left[\beta_2 \tanh\!\left(\frac{W_u x}{\beta_2}\right)\right].$$
   - **Pretraining FP8 & memory management (Section 5.2.2)**: a unified per-tensor activation manager composes **block-wise FP8 saved-activation quantization** (citing [Kimi K2, arXiv:2507.20534 Section 2.4.3](https://arxiv.org/abs/2507.20534) and [DeepSeek-V3, arXiv:2412.19437 Section 3.3](https://arxiv.org/abs/2412.19437)) with host and Mooncake cross-PP remote offload; **elementwise operators are configured with recomputation**; MoE backward rewrites the router-probability gradient to consume `act_output` and `doutput` rather than `output` (inspired by [SonicMoE, Guo et al., 2025](https://arxiv.org/abs/2512.14080)) and saves only dispatch input, **recomputing dispatch** during backward; optimizer uses Per-Head Muon (Section 2.5 / Section 3) with P2P parameter-shard gathering and Pipeline ZeRO-2 GPU double grad buffers + CPU shard accumulation.
   - **Post-training QAT boundary (Section 4.1.4)**: `MXFP4` expert weights with `MXFP8` activations ([Rouhani et al., 2023, OCP Microscaling Formats](https://arxiv.org/abs/2310.10537)) are introduced only during deployment-aware **post-training (SFT and RL)** while attention, latent projections, shared experts, and routers remain higher precision. Pretraining scaffolds must therefore stay in **FP8 (blockwise / MXFP8)** rather than importing `MXFP4` weights.
2. **Official Hugging Face Kimi-K3 Reference** ([`moonshotai/Kimi-K3` `modeling_kimi_linear.py`](https://huggingface.co/moonshotai/Kimi-K3/raw/main/modeling_kimi_linear.py)):
   - `SituAndMul` explicitly upcasts `gate` and `up` to `float32`, evaluates both soft-capped branches and their product in `float32`, and rounds once back to the input `bfloat16` dtype.
3. **TorchTitan Training Baseline** ([`pytorch/torchtitan` @ `ed3867701f33`](https://github.com/pytorch/torchtitan/tree/ed3867701f33f4f7381c27b0b86785c8a7f4cbf3); profiled on local worktree `dcb9d27d900d` with byte-identical Kimi K3 and quantization sources, paired with [`pytorch/ao`](https://github.com/pytorch/ao) `0.19.0.dev20261103+cu132`):
   - **Model, `SiTU-GLU`, & dispatcher baseline**: [`torchtitan/models/kimi_k3/`](https://github.com/pytorch/torchtitan/tree/ed3867701f33f4f7381c27b0b86785c8a7f4cbf3/torchtitan/models/kimi_k3) implements K3's 93-layer architecture, [`torchtitan/models/common/activation.py#L225-L244`](https://github.com/pytorch/torchtitan/blob/ed3867701f33f4f7381c27b0b86785c8a7f4cbf3/torchtitan/models/common/activation.py#L225-L244) implements `SiTUGLU` matching HF's FP32 internal evaluation, [`torchtitan_recipes/tests/models/kimi_k3.py#L75-L131`](https://github.com/pytorch/torchtitan/blob/ed3867701f33f4f7381c27b0b86785c8a7f4cbf3/torchtitan_recipes/tests/models/kimi_k3.py#L75-L131) configures full-BF16 default training (`DistMuon` + foreach `AdamW`), and [`torchtitan/models/kimi_k3/moe.py#L58-L93`](https://github.com/pytorch/torchtitan/blob/ed3867701f33f4f7381c27b0b86785c8a7f4cbf3/torchtitan/models/kimi_k3/moe.py#L58-L93) + [`torchtitan/models/common/moe/moe.py#L128-L218`](https://github.com/pytorch/torchtitan/blob/ed3867701f33f4f7381c27b0b86785c8a7f4cbf3/torchtitan/models/common/moe/moe.py#L128-L218) execute dynamic `AllToAllTokenDispatcher` (`cumsum` `int32` offsets and synchronous shared experts).
   - **FSDP MXFP8 lifecycle baseline**: [`torchtitan/quantization/_fsdp_tensor.py#L265-L355`](https://github.com/pytorch/torchtitan/blob/ed3867701f33f4f7381c27b0b86785c8a7f4cbf3/torchtitan/quantization/_fsdp_tensor.py#L265-L355) & [`#L424-L485`](https://github.com/pytorch/torchtitan/blob/ed3867701f33f4f7381c27b0b86785c8a7f4cbf3/torchtitan/quantization/_fsdp_tensor.py#L424-L485) manage persistent `_ShardedFSDPTensor` weights and `_UnshardedFSDPTensor` operand refills; [`torchtitan/quantization/mxfp8/tensor.py#L83-L110`](https://github.com/pytorch/torchtitan/blob/ed3867701f33f4f7381c27b0b86785c8a7f4cbf3/torchtitan/quantization/mxfp8/tensor.py#L83-L110) quantizes dense weights in `32 x 32` RCEIL tiles (`triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale`) and issues three `copy_` calls when refilling `out`; [`torchtitan/quantization/mxfp8/linear.py#L128-L200`](https://github.com/pytorch/torchtitan/blob/ed3867701f33f4f7381c27b0b86785c8a7f4cbf3/torchtitan/quantization/mxfp8/linear.py#L128-L200) runs `mxfp8_quantize_cuda` (`1 x 32` / `32 x 1` [OCP MX v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)) followed by a separate `triton_mx_block_rearrange` kernel into SM100's `SWIZZLE_32_4_4` (`128 x 4` scale-tile) consumer layout ([NVIDIA PTX `tcgen05` Block Scaling](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-block-scaling)); and [`torchtitan/quantization/mxfp8/experts.py#L43-L53`](https://github.com/pytorch/torchtitan/blob/ed3867701f33f4f7381c27b0b86785c8a7f4cbf3/torchtitan/quantization/mxfp8/experts.py#L43-L53) re-quantizes grouped expert weights on every `fprop`/`dgrad` without an FSDP operand cache.
   - **Measured TorchTitan MXFP8 baseline overheads**:
     - On a 12-step warmed K3 `debugmodel` trace (180 aligned dense/MLA projections in MXFP8, step-12 GPU kernel sum `24.440 ms` vs. `18.947 ms` BF16), **three `aten::copy_` DtoD refill copies per weight unshard** (`1,080` copies across forward and backward) cost **`1.575 ms` (6.44% of GPU kernel time)**; activation/gradient quantization costs **`1.650 ms` (6.75%)**, and separate scale rearrangement costs **`1.016 ms` (4.16%)**.
     - On isolated K3 weight shapes (50-iter median CUDA events after 10 warmups), `_build_operands(..., out=existing)` adds **`+14.98 us` (+23.1%)** over fresh quantization on `latent_up` `[7168, 3584]` (`64.86 -> 79.84 us`) and **`+49.28 us` (+44.2%)** on TP2-local dense `W13` `[16896, 7168]` (`111.62 -> 160.90 us`).

### 1.2 Proved single-boundary dataflow improvements (`nvidia.b200_sxm` HIR)

Each pair in `refill.py`, `activation_scales.py`, and `situ_codesign.py` executes identical arithmetic (verified bitwise across all 65,536 BF16 codes, zero, subnormals, RCEIL ties such as `1.25 -> 119`, 16-tile asymmetric `fprop != dgrad` weights, and `NaN`/`Inf` block saturation) and differs only in whether intermediate tensors cross a `gmem` materialization boundary:

| Boundary (`128 x 128` tile) | TorchTitan baseline (`gmem` R / W / Peak) | Proposed HIR (`gmem` R / W / Peak) | Proved `gmem` reduction | General byte formula saved |
|---|---:|---:|---:|---|
| **1A. FSDP `32 x 32` weight refill** (`refill.py`) | `50,176` / `34,816` / `67,584 B` | `32,768` / `17,408` / `50,176 B` | **`-17,408 B` R, `-17,408 B` W, `-17,408 B` peak** | $N K + 2 \cdot \frac{N K}{32} = \frac{17}{16} N K$ B R & W per unshard |
| **1B. Activation `SWIZZLE_32_4_4` scale** (`activation_scales.py`) | `33,280` / `17,408` / `50,176 B` | `32,768` / `16,896` / `49,664 B` | **`-512 B` R, `-512 B` W, `-512 B` peak** | $\frac{M K}{32}$ B R & $\frac{M K}{32}$ B W per `1 x 32` cast |
| **1C. Forward `SiTU-GLU -> MXFP8`** (`situ_codesign.py`) | `98,304` / `49,664` / `114,688 B` | `65,536` / `16,896` / `82,432 B` | **`-32,768 B` R, `-32,768 B` W, `-32,256 B` peak** | $2 R F$ B R & $2 R F$ B W per FFN/expert call |

Why these three HIR results are structurally airtight:

- **Direct FSDP refill (`DirectDestination`)**: `AllocationSummaryMetadata` confirms all four entry parameters (`weight_NK`, `q_dest_NK`, `fprop_dest`, `dgrad_dest`) are tracked as persistent within the invocation while `DirectDestination` eliminates the three intermediate `gmem` temporaries and `InsertSlice` copies, using exact affine `SWIZZLE_32_4_4` strides (`Layout(((NB, 32), KB), ((4, 16), 1))`) for both `fprop` and transposed `dgrad` scales. Note that HIR `evaluate()` is purely functional (`docs/spec/schedule.md` Section 6: it returns SSA values without mutating caller tensors); cross-invocation `_UnshardedFSDPTensor` Python identity and `_unsafe_preserve_version_counter` remain TorchTitan runtime contracts, and lowering requires the Part 3 P0 `out=` host-binding contract. This justifies adding an out-buffer interface to the TorchAO `32 x 32` weight quantizer and adopting the same FSDP post-unshard cache for grouped MoE `W13`/`W2` (which stock `torchtitan/quantization/mxfp8/experts.py` currently re-quantizes on every `fprop` and `dgrad`).
- **Direct blocked-scale emission (`DirectBlockedScale`)**: permutes local `[M, K/32]` `u8` RCEIL scales via `Layout(((M // 32, 32), K // 32), ((4, 16), 1))` before writing `[K/128, 32, M/32, 4]` to `gmem`, removing the separate `triton_mx_block_rearrange` kernel launch and natural-scale `gmem` round trip (`3.58 KiB` per `128 x 7168` dense row tile).
- **Fused FP32 `SiTU-GLU -> BF16 -> MXFP8` (`FusedSituMxfp8`)**: preserves exact FP32 soft-cap evaluation and the single BF16 rounding boundary before `1 x 32` RCEIL scaling while keeping the `2 B/elem` BF16 intermediate inside register ownership.

### 1.3 Three-way forward/backward co-design (`W13 -> SiTU-GLU -> W2`)

In a training step, `SiTU-GLU` sits between `W13` (`[R, 2F]` gate/up outputs) and `W2` (`[R, F] -> [R, D]`), and backward needs:
1. `q_row, s_row` (`[R, F]` `1 x 32` MXFP8) in forward for `W2` `fprop`;
2. `q_col, s_col` (`[F, R]` `32 x 1` MXFP8) in backward for `W2` `wgrad`;
3. `dgate, dup` (`[R, F]` BF16) in backward for `W13` `dgrad`/`wgrad`;
4. `prob_dot = sum_f(act_output * dy)` (`[R, 1]` FP32) in LatentMoE backward when using K3 Section 5.2.2's SonicMoE rewrite (`5-infrastructure.tex:154-156`) to avoid saving `W2`'s post-projection `output`.

`situ_codesign.py` authors and verifies all three forward/backward co-design points at `[R = 128, F = 128]` (all 7 outputs bitwise identical across the three HIR modules; `0` ULP vs. PyTorch on `q_row, s_row, q_col, s_col, du` and `<= 1` BF16 ULP on `dg` from C++ ATen FMA `1 - tanh^2`):

| Co-design (`[R = 128, F = 128]`) | Saved tensors (`fwd -> bwd`) | Saved bytes (`vs. A`) | Combined `fwd + bwd` `gmem` R / W | Trade-off |
|---|---|---:|---:|---|
| **A. `BaselineBf16SaveStep`** (stock TorchTitan `bf16` save + separate casts) | `gate`, `up`, `situ_bf16` | `98,304 B` (`baseline`) | `262,144 B` R / `132,608 B` W | Writes `situ_bf16` once and reads it 3x (`fprop` cast, `wgrad` col cast, `prob_dot`). |
| **B. `FusedDualMxfp8SaveStep`** (fused dual `1x32` + `32x1` MXFP8 in fwd) | `gate`, `up`, `q_col`, `s_col` | `82,432 B` (**`-16.1%`**) | `163,840 B` R / `99,840 B` W (**`-96.0 KiB` R, `-32.0 KiB` W**) | Lowest total `gmem` traffic; saves `1.03125 B/elem` `q_col+s_col` instead of `2 B/elem` `situ_bf16`; recomputes lightweight `SiTU` for `prob_dot`. |
| **C. `K3RecomputeSituStep`** (Kimi K3 Section 5.2.2 elementwise recompute) | `gate`, `up` only (`0 B` `SiTU` saved; or dispatch-recomputed) | `65,536 B` (**`-33.3%`**) | `163,840 B` R / `99,840 B` W (**`-96.0 KiB` R, `-32.0 KiB` W**) | **Minimum activation memory** AND equal `gmem` IO to B: fused backward already computes `tanh(g/4), sigmoid(g), tanh(u/25)` for `(dgate, dup)` and reuses them in registers to emit `q_col, s_col` + `prob_dot`. |

**Co-design takeaway:** Modeling forward and backward together in HIR reveals that **Co-design C (`K3RecomputeSituStep`) strictly dominates Co-design A** and matches **Co-design B's** `128 x 128` `gmem` traffic while saving **an additional `16,896 B` (`1.03125 B/elem`) of activation memory**—because `SiTU` backward already loads `(gate, up)` and evaluates the exact FP32 transcendentals needed to reconstruct `y_bf16`, `q_col, s_col`, and `prob_dot` in registers. Composing Co-design C with K3 Section 5.2.2's block-wise FP8 offload on `(gate, up)` (or MoE dispatch recomputation) further halves the remaining saved input state.

---

## Part 2. HIR Modeling Issues That Make Remaining Parts Unreliable

While Part 1's inter-kernel `gmem` byte deltas, ISL alias proofs, and bitwise evaluator checks are exact, pushing current HIR (`8fb36e6cd`) into **intra-kernel SM100 micro-architecture** or **K3's MoonEP distributed runtime** hits structural modeling gaps demonstrated in `probes.py`.

### 2.1 On-chip memory-pathway modeling issues

1. **TMA `CopyAsyncTensor` expresses spatial staging (`SW32/64/128`, `buffers=N`), but serializes execution (`Mechanism.ON_RETURN`)**:
   - `TmaFp8ScaleStaging` (`probes.py`) proves that `T.copy_async_tensor()` on `nvidia.b200_sxm` already accepts both `fp8e4m3` (`Swizzle(3, 4, 3)` `SW128`) and `f8e8m0` blocked scales (`Bits(dtype) % 8 == 0`) with `buffers=2` `smem` rings (`16,896 B` `smem` R/W, `32,768 B` `smem` peak).
   - However, `completion.py` registers `CopyAsyncTensor` and `CopyReduceAsyncTensor` as `Mechanism.ON_RETURN` (lowering loads to self-waiting `CopyAsyncTensorTx`), and `docs/spec/analysis.md` lays all occurrences end-to-end with zero cross-occurrence or cross-iteration overlap. Consequently, adding multi-stage TMA rings in HIR charges the full `N x` `smem` capacity cost while predicting **zero software-pipelined latency hiding** in `--performance`.
2. **Missing SM100 `smem -> tmem` (`tcgen05.cp` / `utccp`) and block-scaled `tcgen05.mma` pathways**:
   - `TmemStorageProbe` (`probes.py`) verifies that `"tmem"` (`256 KiB`/CTA on `sm_100`) is modeled for capacity (`65,536 B` peak for `[128, 128]` `f32`), but `T.copy_async_tensor` only connects `{gmem, smem}` and `T.tiled_mma` only registers SM80/SM89/SM90 atoms (`mma.py`).
   - Because `tcgen05.mma` (accumulating in `tmem` and reading `SWIZZLE_32_4_4` scales from `tmem`), `tcgen05.cp` (`smem -> tmem`), and `tcgen05.ld`/`st` (`tmem <-> rmem`) are absent, Part 1's kernels had to stage permutations in `rmem`. Those `rmem`-staged models **cannot reliably predict register pressure/spills or `smem` epilogue staging peaks** (e.g., warp-shuffled `smem` + TMA-store scale/epilogue writeback).
3. **Missing CTA-cluster TMA multicast (`multicast::cluster`) and 2-SM cooperative (`cta_group::2`)**:
   - On SM90/SM100 dense and grouped GEMMs, TMA cluster multicast and 2-SM `tcgen05` load `A`/`B` tiles once from HBM/L2 and broadcast across 2-4 CTAs. Without cluster multicast in HIR, `@total` `gmem` read traffic charges each CTA independently, **overcounting GEMM HBM reads by $2\times$-$4\times$**.
4. **Missing TMA out-of-bounds zero-fill and sub-byte `f4e2m1` packing**:
   - Hardware TMA tensor maps zero-fill ragged MoE expert tails out of bounds, whereas TorchTitan's software path pads each local expert to `128` rows in `gmem` (up to `128 * (896 / EP - 1)` extra rows in K3). `T.copy_async_tensor` lacks an OOB `fill` attribute (unlike `T.copy_async(fill=0.0)`), and rejects 4-bit `f4e2m1` (`SubByteFp4TmaProbe`: `Bits('dtype0') % 8 == 0`) if extending to post-training `MXFP4`.
5. **Built-in `tf.quant`, generic `f8e8m0` `Cast`, and functional `ScheduleOp` evaluation limits**:
   - `tf.quant` (`docs/spec/hir.md`) is fixed to per-token-group `fp8e4m3` + `f32` `amax / 448` scales. `OrdinaryE8m0CastProbe` (`probes.py`) proves that `tf.cast(amax / 448, "f8e8m0")` emits `[0, 118, 118, 119, 127, 127, 128, 128]` on `[0, 1, 1.25, 2, 448, 449, 896, 897]`, whereas MX `RCEIL` emits `[0, 119, 119, 120, 127, 128, 128, 129]` (rounding `1.0`, `1.25`, `2.0`, `449.0`, `897.0` upward to prevent FP8 overflow saturation).
   - Pure-SSA `ScheduleOp` evaluation does not mutate destination tensors (`docs/spec/schedule.md` Section 6), liveness leaves retained callees that write a formal uncovered (`docs/spec/analysis.md`), and one-CTA `128 x 128` tile proxies do not by themselves prove multi-tile tail handling, cross-CTA race freedom, or FSDP storage/version-counter lifecycle safety across invocations.

### 2.2 Distributed and MoonEP modeling issues

1. **MoonEP's static $S \times K$ rank balance with dynamically skewed within-rank expert counts** ([arXiv:2607.24653v2 Section 5.2.1](https://arxiv.org/html/2607.24653v2#S5.SS2.SSS1)):
   - MoonEP plans online redundant experts ($\le E / R$ reserved slots per rank) from current router outputs so every EP rank receives **statically $S \times K$ tokens** (eliminating per-layer host D2H shape sync), **while per-expert token counts `offsets_E` within each rank remain dynamically skewed** and drive a workload-aware grouped-GEMM tile scheduler, followed by home-rank gradient reduction of migrated experts.
   - HIR `ShardLayout` (`Split`, `Broadcast`, `Partial`) partitions tensor axes uniformly across `Mesh` coordinates (`examples/qwen3_training` likewise had to assume uniform expert routing). HIR cannot express data-dependent `all_to_allv` split vectors, dynamic redundant-expert weight prefetch + home-rank gradient routing, or skewed `offsets_E` grouped-GEMM tail/makespan imbalance.
2. **MoonEP zero-copy communication-buffer views**:
   - MoonEP's fused permute/dispatch writes tokens directly into remote expert-grouped offsets inside a fixed $S \times K$ symmetric communication buffer and hands zero-copy tensor views to grouped GEMM (avoiding DeepEP's worst-case $S \times K \times R$ copy-free buffer). In HIR, any non-identity `Reshard` across `gpu` owners is a value-producing collective boundary that breaks `VIEW` aliasing, so zero-copy RDMA/NVSHMEM buffer reuse across dispatch and compute cannot be proved in `AllocationSummaryMetadata`.
3. **Multi-stream compute/compute overlap, remote PP offload, and P2P Per-Head Muon**:
   - K3 overlaps **shared-expert GEMMs on a secondary CUDA stream** against routed-expert dispatch/GEMMs, overlaps layer-granular FP8 activation prefetch/offload (including Mooncake Transfer Engine cross-PP-rank offload) and backward dispatch recomputation with grouped-GEMM backward, and uses **peer-to-peer (P2P) shard fetches** rather than whole-buffer all-gathers for Per-Head Muon Newton-Schulz orthogonalization (Section 5.2.2).
   - As `HsdpFusedRefresh` vs. `HsdpSeparateRefresh` (`probes.py`) confirms on a `2 x 2` `gpu` mesh, HIR `Reshard` carries no stream/event/channel token, has no P2P subset-exchange op, and treats child `@module` calls as same-kernel device calls (`gmem` R `4,496 B`, W `3,220 B`, logical comm `259 B`/rank, peak `724 B` identical in both variants). Overlap and kernel-launch fusion decisions must therefore be exported from HIR `Reshard` boundaries to an external multi-lane scheduler (extending `examples/qwen3_training/policies.py` from 1 compute + 1 comm lane to multi-stream compute + offload + P2P lanes).

### 2.3 Critical assessment: authoring artifacts vs. true HIR limits

An earlier exploration audit raised five objections against HIR-level low-precision dataflow claims. Re-evaluating each against `docs/spec/` and our corrected modules separates **fixable authoring mistakes** from **genuine HIR modeling limits**:

| Hypothesis / concern | Verdict | Why |
|---|---|---|
| **1. "Direct blocked-scale HIR cannot prove the `512 B` saving because `tf.bitcast` does not permute scales"** | **Authoring bug (resolved); store-coalescing caveat holds** | The initial prototype applied shape-only `tf.bitcast` to row-major `(128, 4)` scales and tested only constant `absmax = 448` (`byte 127`). Authoring the affine `Layout(((M // 32, 32), K // 32), ((4, 16), 1))` + `tf.reshard` in `activation_scales.py` fixes the permutation (`512/512` exact across 28+ scales) and proves the `-512 B` `gmem` R/W/peak delta. What HIR truly does *not* prove is vector-coalesced global byte stores vs. `smem`+TMA writeback. |
| **2. "Refill checks prove returned values, not caller-buffer mutation (`FORWARD, writes=false`; `analysis.md` formal-write gap)"** | **Valid for runtime lifecycle; does not negate intra-kernel byte delta** | `ScheduleOp` `evaluate()` is purely functional (`docs/spec/schedule.md` Sec. 6), `docs/spec/analysis.md` leaves liveness ordering of a `ScheduleOp` writing a formal inside a retained callee uncovered, and `<fn>_host` (`cuda/docs/spec/passes.md` Sec. 7.3) appends new `out` buffers rather than binding `out=` parameters in place. Cross-call FSDP `_UnshardedFSDPTensor` identity and version counters must therefore be tested in TorchTitan, while the `-17,408 B` temporary `gmem` elimination inside one refill remains exact. |
| **3. "Forward-only `SiTU` fusion overstates savings because `W2` `WGRAD` still needs `SiTU` output"** | **Valid against forward-only HIR (resolved via fwd/bwd co-design)** | Modeling the full `fwd + bwd` step in `situ_codesign.py` (`q_row, s_row, q_col, s_col, dgate, dup, prob_dot`) resolves the single-use objection and proves K3 Sec. 5.2.2 recomputation (`K3RecomputeSituStep`) saves `-33.3%` saved state and `-96 KiB` R / `-32 KiB` W step-wide. Remaining open boundaries are downstream `scaled_addmm_` in-place `WGRAD` rounding and compiled FMA 1-ULP `dg` drift. |
| **4. "Unsharded `rmem` is `Broadcast` across threads; 1-CTA `128 x 128` tiles omit lane reductions and ragged tails"** | **Genuine HIR modeling footgun** | On `thread`-owned `rmem`, any axis not explicitly `Split` over `(row_group, lane)` defaults to `Broadcast` (replicated per thread), inflating `@thread` `rmem` and `special`-op counts relative to warp-shuffled lane reductions. Single-CTA aligned tiles likewise do not prove multi-tile tail handling or cross-CTA race freedom. |
| **5. "Lower logical `gmem` bytes can still lose at runtime due to cache sectors, register spills, TMA overlap, or NCCL overlap"** | **Genuine scope invariant** | HIR prices logical authored bytes and capacities; it does not model L1/L2 sector write-allocate, register allocator spills, cross-trip TMA pipelining, or multi-stream NCCL overlap. Static byte reductions select and verify scaffold designs before SM100 kernel benchmarking, not instead of it. |

---

## Part 3. Derived Requirements for Lowering and Codegen

Every gap below is reproduced programmatically by `verify_part2_and_part3_probes()` in `run.py` against current `main`, giving a concrete roadmap for lowering and codegen:

| Priority | Subsystem | Current failure / probe in `run.py` | Required lowering / codegen contract |
|---|---|---|---|
| **P0** | **CUDA C++ `f8e8m0` dtype & metadata ABI** (`cuda/codegen/context.py`) | `MinimalE8m0CodegenProbe`: `ValueError: unsupported dtype for CUDA codegen: 'f8e8m0'` | Map `DType.f8e8m0` in CUDA C++ codegen (`__nv_fp8_e8m0` / `uint8_t` storage ABI) and allow zero-cost `u8 <-> f8e8m0` bitcast/pointer reinterpretation across host/device signatures. |
| **P0** | **Host-destination (`out=`) binding on HIR entries** (`cuda/passes/transforms/host_entry.py`) | `DirectDestination` requires writing into pre-allocated FSDP `_UnshardedFSDPTensor` buffers | Allow `@func` parameters with `WRITE` scheduled copies / `InsertSlice` roots to bind directly to caller-passed `gmem` tensors in synthesized `<fn>_host` wrappers instead of appending fresh `out` allocations. |
| **P1** | **Scalar & broadcast HIR->TIR lowerings** (`cuda/codegen/tir/arith.py`, `passes/transforms/lowering.py`) | `DirectDestination` fails on `RepeatInterleave`; `FusedSituMxfp8` fails on `Tanh`; symbolic dim `DIV` fails | Lower `Tanh`, `Sigmoid`, `Log2`, `Exp2`, `Ceil`, `Max`, and `Where` to FP32 device intrinsics (`tanhf`, `exp2f`, `log2f`, `ceilf`, `fmaxf`, ternary select); lower `RepeatInterleave` via affine stride-0 broadcast views rather than materializing copies; support exact integer `BinaryKind.DIV` in tile index lowering. |
| **P1** | **Low-precision autodiff & tuple launch lowering** (`ir/hir/nn/matmul.py`, `verifier/verify.py`, `lowering.py`) | `OutDtypeMatmulAutodiffProbe` (`MatMul(out_dtype='f32')`), `PureSituAutodiffProbe` (`Tanh` autodiff), `HsdpFusedRefresh` (`Launch` tuple arg) | Add `differentiate` rules for `MatMul(..., out_dtype="f32")` (emitting `dgrad`/`wgrad` with explicit accumulation dtype), `Tanh`, `Sigmoid`, and `Where`; flatten `saved` `TupleType` arguments across synthesized `Launch` boundaries; support multi-buffer material tuple returns in `ConvertHIRToTIR`. |
| **P2** | **Host `CUtensorMap` encoding & split-phase TMA `mbarrier` pipelining** (`cuda/codegen/tir/memory/copy_async_tensor.py`, `cuda/analysis/completion.py`) | `TmaBf16CodegenProbe` fails CUDA codegen (`CopyAsyncTensorTx` TensorMap gate); `SubByteFp4TmaProbe` fails `Bits % 8 == 0` | Emit host `cuTensorMapEncodeTiled` descriptors passed as `__grid_constant__ const CUtensorMap`; split `CopyAsyncTensor` completion into `Group.TMA` (`mbarrier` arrive in producer warp, parity wait in consumer warpgroup across `buffers=N` loop trips); add TMA OOB `fill` mode, `multicast::cluster`, and packed sub-byte (`f4e2m1`) box width rules. |
| **P2** | **SM100 `tcgen05` & `TMEM` instruction family** (`cuda/ir/tir/nn/`, `cuda/ir/tir/memory/`) | `TmemStorageProbe` has no scheduled `smem -> tmem` or block-scaled MMA carrier on `nvidia.b200_sxm` | Register `T.cuda.sm100.Tcgen05Mma` (`fp8e4m3` / `f4e2m1` block-scaled MMA with `SWIZZLE_32_4_4` `f8e8m0` TMEM scales, `f32` `tmem` accumulator, `cta_group::1`/`2`), `T.cuda.sm100.Tcgen05Cp` (`smem -> tmem` scale/operand copy), and `T.cuda.sm100.Tcgen05Ld` / `St` + `tcgen05.wait` (`tmem <-> rmem` epilogue transfer). |
| **P3** | **Ragged grouped-GEMM (`offsets_E`) & multi-lane schedule export** (`ir/hir/`, `examples/qwen3_training/facts.py`) | MoonEP skewed `offsets_E`, shared-expert stream overlap, FP8 offload, and P2P Muon cannot be lowered natively | Support ragged tile iteration bounded by runtime `int32` `offsets_E[e]..offsets_E[e+1]` with TMA OOB zero-fill; extend HIR graph export with stream-lane tags, async host/remote offload edges, and P2P shard-transfer descriptors. |
