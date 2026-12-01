# AnySplat: where the memory goes and what quantization can buy

Static analysis of AnySplat inference (`src/models/anysplat`, released
`lhjiang/anysplat` weights) with the evaluation question we asked of MVSplat:
does weight and activation quantization reduce peak VRAM and latency, or does
something quantization can't touch dominate?

All numbers come from `tools/anysplat_budget.py` (no dependencies; re-run it
for other view counts, resolutions, or keep ratios). Parameter counts are exact
and come from the `model.safetensors` header. Activation sizes come from
tracing tensor shapes through the code. They are estimates, not measurements,
and they ignore allocator fragmentation and CUDA workspaces. The default
resolution is 448×448 (what `process_image` produces), batch 1.

## Summary

1. **There is no cost volume.** MVSplat builds a plane-sweep volume (views ×
   depth candidates × feature map) by warping features between views, and that
   volume dwarfs its ~12M weights. AnySplat gets depth from a DPT head on VGGT
   transformer tokens, and multi-view reasoning happens in global attention,
   which uses fused SDPA and so is O(tokens) memory. There is no
   depth-candidate dimension anywhere.
2. **Weights are a big share of peak VRAM, so weight quantization pays off.**
   The model has 1.19B parameters, 2.74 GiB as released. At 2–8 views the
   weights are 50–80% of the estimated peak. Int8 weights on the aggregator
   and camera head save 1.44 GiB: peak drops from 3.48 to 2.04 GiB at 2 views,
   41% lower. Int4 on the aggregator saves 1.84 GiB (−53%).
3. **The activation counterpart of MVSplat's cost volume is full-resolution
   fp32 head output.** The two DPT heads run in fp32, at full image
   resolution. The Gaussian head emits an 84-channel map per pixel, and
   voxelization copies it twice. That is roughly 320–380 fp32 values per pixel
   per view at peak, about 0.24–0.29 GiB per 448² view, growing linearly with
   the number of views. It passes the weights at about 8 views. None of it is
   in an `nn.Linear`, so TorchAO's Linear configs cannot shrink it. The levers
   are dtype, chunking, and a voxelization rewrite (below).
4. **For latency, W8A8 targets the largest FLOP bucket only up to ~16
   views.** Aggregator GEMMs are 67% of FLOPs at 2 views and 32% at 32 views.
   Past ~24 views, global attention is the majority: it grows as (V·P)², and
   TorchAO's Linear configs leave it in bf16.

## Model inventory

| Module | Params | Released dtype | Size | Contents |
|---|---:|---|---:|---|
| `encoder.aggregator` | 909.1M | bf16 | 1.69 GiB | VGGT: DINOv2-L/14 patch embed (24 blocks) + 24 frame-attention + 24 global-attention blocks, all 1024-d. 906.0M of it is `nn.Linear` (72 × qkv/proj/fc1/fc2). |
| `encoder.camera_head` | 216.2M | fp32 | 0.81 GiB | 4-block 2048-d transformer trunk run 4 times (iterative pose refinement) over **one token per view**. 216.0M is `nn.Linear`. |
| `encoder.depth_head` | 32.7M | fp32 | 0.12 GiB | DPT, `Conv2d` / `ConvTranspose2d` only. Depth → Gaussian means. |
| `encoder.gaussian_param_head` | 32.8M | fp32 | 0.12 GiB | DPT + image skip conv, 84 output channels (opacity, scale 3, rotation 4, SH-4 colour 75, confidence). |
| `decoder` | 0 | | | gsplat rasterizer. |
| **Total** | **1,190.7M** | | **2.74 GiB** | |

The aggregator's weights are bf16, but its residual stream is fp32. Under
autocast, DINOv2's final LayerNorm emits fp32, and each block adds its bf16
attention/MLP output back onto that stream. So the four saved layers (4, 11,
17, 23, each `cat(frame, global)` = 2048 channels) are fp32, which is why the
fp32 heads can consume them directly.

## Inference walkthrough (V views, 448×448, P = 32·32 + 5 = 1029 tokens/view)

| Phase | What is live at its peak | Size |
|---|---|---|
| Aggregator | 4 saved layers `[V, P, 2048]` fp32 + one block's working set | 0.05 GiB/view |
| Depth head (8-view chunks) | `[8, 128, 448, 448]` fp32, interpolated, plus its pos-embed sum | 1.9 GiB at V ≥ 8 |
| Gaussian head (8-view chunks) | interpolated 128-ch map + `input_merger` conv + its non-inplace ReLU, or the `out + direct` sum: 3 × 128 ch × 8 views | 2.3 GiB at V ≥ 8, plus finished chunks at 84 ch/view |
| `torch.cat` of head chunks | 2 × `[V, 84, H, W]` fp32 | 0.13 GiB/view |
| **`voxelizaton_with_fusion`** | head output (84 ch, still referenced), `anchor_feats_flat` (permute → copy, 83 ch), `weighted_feats` (83 ch), fused voxel features (83·keep), indices and `torch.unique` scratch | **0.24–0.27 GiB/view** |
| Gaussian adapter | stacked copy of voxel features + covariances + SH (75) | ≤ voxelize |
| Decoder (gsplat) | Gaussians + `harmonics.permute().contiguous()` + per-camera projection/tile buffers | ≤ voxelize |

Estimated peak (GiB): weights + largest phase. "keep" = Gaussians after
voxel fusion / (V·H·W), which the encoder prints on each forward pass. 1.0 is
the upper bound.

| Views | Peak phase | Activations (keep 1.0) | Peak as released | W8 agg + W8 cam | W4 agg + W8 cam | Weight share of peak |
|---:|---|---:|---:|---:|---:|---:|
| 2 | Gaussian head chunk | 0.74 | 3.48 | 2.04 | 1.64 | 79% |
| 4 | Gaussian head chunk | 1.38 | 4.13 | 2.68 | 2.28 | 66% |
| 8 | Gaussian head chunk | 2.67 | 5.42 | 3.97 | 3.57 | 51% |
| 16 | voxelize | 4.33 | 7.07 | 5.63 | 5.23 | 39% |
| 32 | voxelize | 8.66 | 11.40 | 9.96 | 9.56 | 24% |
| 64 | voxelize | 17.32 | 20.06 | 18.62 | 18.22 | 14% |

FLOPs per forward pass at 448² (TFLOP):

| Views | Aggregator Linear (bf16) | DINO + frame attention | Global attention | DPT heads (fp32) | Global attention share |
|---:|---:|---:|---:|---:|---:|
| 2 | 3.73 | 0.42 | 0.42 | 0.99 | 7% |
| 8 | 14.92 | 1.67 | 6.66 | 3.97 | 24% |
| 32 | 59.66 | 6.66 | 106.59 | 15.89 | 56% |

The DPT heads run in fp32/TF32 at roughly half the bf16 tensor-core rate,
so their wall-clock share is about twice their FLOP share.

## Recommendations

### Quantization (TorchAO configs, `configs/anysplat.yaml`)

| Target | Config | Saves | Why |
|---|---|---:|---|
| Aggregator Linear (288 modules) | `Int8DynamicActivationInt8WeightConfig` | 0.84 GiB | Largest weight block and largest FLOP bucket for V ≤ 16. Per-token dynamic scales give the 5 camera/register tokens per frame their own scale; those tokens carry much larger activations than patch tokens, which is why A8 is a reasonable first try and A4 is not. `Int8WeightOnlyConfig` saves the same memory with less accuracy risk but no int8 GEMM speedup. |
| ↳ alternative | `Int4WeightOnlyConfig` (group 128) | 1.24 GiB | The biggest weight saving; validate pose accuracy and PSNR. |
| Camera head trunk + adaLN (17 modules) | `Int8WeightOnlyConfig` | 0.60 GiB | 216M fp32 params doing almost no compute: activations are `[1, V, 2048]`, so these are GEMVs, bandwidth-bound. The trunk weights are read 4 times per forward pass (≈3 GiB of DRAM traffic in fp32, ≈0.75 GiB in int8). Dynamic activation quantization adds overhead and buys nothing at M = V. Poses drive everything downstream in a pose-free model, so check pose error, not just PSNR. A plain bf16 cast already saves 0.40 GiB. |
| Depth head, Gaussian head | none (`null`) | | `Conv2d` only; TorchAO's Linear configs don't apply. They produce geometry and Gaussian parameters, the same role as the modules kept in FP32 in `configs/mvsplat.yaml`. |

The ceiling for TorchAO Linear quantization is 1.44–1.84 GiB: 41–53% of the
peak at 2 views, 27–34% at 8, 13–16% at 32.

### Activations (code changes in the vendored model, not TorchAO)

Ordered by payoff at large V. Each estimate is for 448², keep 1.0.

1. **Rewrite the voxelization accumulation per view.** `anchor_feats_flat`
   and `weighted_feats` are full `[V·H·W, 83]` fp32 copies (127 MiB per view
   together). Computing the per-voxel softmax weights first (1 channel), then
   `index_add_`-ing each view's weighted features into the voxel buffer, needs
   those copies for only one view at a time. Saves ≈(V−1)·127 MiB, about
   −3.9 GiB at V = 32, and the result is numerically identical up to
   summation order. This is the largest single lever above ~8 views.
2. **Run both DPT heads under bf16 autocast.** Upstream explicitly disables
   autocast for these heads. bf16 halves the chunk transient (2.3 → 1.15 GiB)
   and the 84-channel output, and roughly doubles head throughput. Keep point
   positions and voxel indices in fp32: `voxel_size` is 0.002, and bf16's
   8-bit mantissa would move points across voxel boundaries. Validate the
   depth head separately, since it is the geometry path.
3. **Smaller `frames_chunk_size`.** It is 8 for both heads, so the
   head-chunk transient is fixed at about 2.3 GiB once V ≥ 8. Chunks of 2 cut
   it to about 0.6 GiB with no numerical change. That helps when the head
   chunk is the peak (V ≈ 3–12): at V = 8 the peak drops by about 0.5 GiB
   until voxelization becomes the peak.
4. **Store the Gaussian-head output in fp8/int8.** If the head output still
   dominates after (1)–(3), it is only consumed by voxelization and the
   adapter, so it can be stored quantized per channel and dequantized per
   view inside the per-view loop from (1).

### Latency

- W8A8 on the aggregator is the main lever up to ~16 views.
- Beyond that, global attention dominates: 56% of FLOPs at 32 views, 72% at
  64. It runs through `F.scaled_dot_product_attention` in bf16. Speeding it
  up needs an FP8 / int8 attention kernel (e.g. SageAttention-style), not a
  TorchAO Linear config.
- Moving the DPT heads to bf16 (item 2 above) is likely worth more wall-clock
  time than any Linear quantization at small V.

## Caveats and things to check on the first GPU run

- **Autocast and TorchAO.** The aggregator runs under bf16 autocast with an
  fp32 residual stream, so each quantized Linear receives fp32 LayerNorm
  output. TorchAO's tensor subclasses dispatch `F.linear` before autocast
  casts the input. Check the output dtypes and that PSNR and poses match the
  unquantized model.
- **Distillation must be off.** The Hydra experiments (`dl3dv.yaml` etc.) set
  `distill: true`. That keeps a second copy of the aggregator and heads
  (+2.5 GiB) and moves it CPU↔GPU on every forward pass.
  `harness/anysplat.py` forces it off. The released `config.json` already has
  it off.
- **Host syncs inside `forward`.** `EncoderAnySplat.forward` prints scene
  scale and Gaussian statistics (`.mean()`, `.min()`, `.max()`) on every
  call. That forces a device sync, which inflates encode timings equally for
  baseline and quantized runs.
- **Peak outside named modules.** When `evaluate.py` gains AnySplat support,
  `--memory-breakdown` will attribute the V ≥ 16 peak to
  `outside_stages_mib`. Voxelization is a method of the encoder, not a child
  module, so no hook covers it.

## Reproducing

```bash
python tools/anysplat_budget.py                          # 448x448, V = 2..64
python tools/anysplat_budget.py --views 2 8 --keep 0.5   # with voxel fusion
python tools/anysplat_budget.py --hw 224 448             # training resolution
```
