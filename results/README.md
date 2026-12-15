# Results: per-module precision sweep and activation outliers

Produced on NYU Burst (one A100 40 GB per job) by `tools/sweep.py` and `tools/outliers.py`
through `tools/burst/sweep_<model>.sbatch`, at commit `f7182f0` of `feature/quant-sweep`.
Every model is evaluated on the same first 20 RealEstate10K test scenes (2 context views,
256×256). AnySplat is pose-free and uses 8 frames per scene from those scenes
(`tools/burst/re10k_to_images.py`). Outlier scans use 10 scenes.

| Model | Checkpoint |
|---|---|
| MVSplat | `re10k.ckpt` |
| DepthSplat | `depthsplat-gs-small-re10k-256x256-view2-cfeab6b1.pth` |
| AnySplat | `lhjiang/anysplat` `model.safetensors` |
| ReSplat | `resplat-base-re10k-256x256-view2-b90d1b53.pth` (2 refinement steps) |

## Layout

```text
results/
├── sweeps/<model>/
│   ├── summary.csv          # one row per run; start here
│   ├── fp32.json            # FP32 baseline: metrics, per-stage and per-module memory
│   ├── <target>__<precision>.json   # one run: metrics vs ground truth and vs FP32, per scene
│   └── targets.json         # the targets swept
├── outliers/<model>/
│   ├── outliers.csv         # per layer: massive activations, channel-wise outliers
│   ├── outliers.json
│   └── 3d/*.png             # |A| surfaces of the worst layers
├── determinism/anysplat/    # FP32 repeat and fp16 frame_blocks with deterministic algorithms
└── superseded/              # kept for reference, do not use
    ├── cost_volume_mixed_chunking/  # old cost-volume rows: FP32 unchunked vs quantized chunked
    └── int8_cpu_fallback/           # ReSplat int8 runs whose matmuls torchao ran on the CPU
```

`summary.csv` columns: `d_*` are deltas against the FP32 baseline vs ground truth;
`*_vs_fp32` compare the run's renders with the FP32 renders (JOD 10 = indistinguishable);
`applied_precision` says what actually ran (`fp8_sim` = simulated fp8, since the A100 has no
fp8 tensor cores; `int8 (k/n simulated)` = k Linears whose sizes are not multiples of 8 were
simulated on the GPU instead of running torchao's CPU fallback; `(fp16 warp)` = the cost
volume rounds through int8/fp8 but warps in fp16). ReSplat rows also give `psnr_steps`, the
PSNR after 0, 1 and 2 refinement steps.

## Headline numbers

Quantizing every Linear (`all_linear`), 20 scenes:

| Model | FP32 PSNR | FP32 peak VRAM (MB) | fp16 ΔPSNR | fp8 (sim) ΔPSNR | int8 ΔPSNR | int8 JOD vs FP32 |
|---|---|---|---|---|---|---|
| MVSplat | 26.86 | 1212 | +0.000 | −0.039 | +0.009 | 9.98 |
| DepthSplat | 27.08 | 1372 | −0.000 | +0.022 | −0.030 | 9.95 |
| AnySplat | 21.14 | 5479 | +0.073 | −2.972 | −3.762 | 6.25 |
| ReSplat | 29.70 | 6051 | +0.010 | −0.054 | −0.171 | 9.92 |

Peak VRAM (MB) with only the cost volume quantized, computed all at once vs 16 depth
candidates at a time. Accuracy is unchanged in every case (within 0.011 dB):

| Model | Cost volume | fp32 | fp16 | fp8 (sim) | int8 |
|---|---|---|---|---|---|
| MVSplat | all depths at once | 1229 | 717 | 1091 | 1218 |
| MVSplat | 16 depths per chunk | 636 | 641 | 641 | 641 |
| DepthSplat | all depths at once | 1388 | 876 | 1250 | 1378 |
| DepthSplat | 16 depths per chunk | 632 | 633 | 632 | 632 |

ReSplat's peak (about 6050 MB) is set elsewhere in the model, so it does not move; its cost
volume's own activation peak drops from 1148 MB (fp32, all at once) to 349 MB when chunked.

Activation outliers in the FP32 models (inputs of Linear and Conv2d layers):

| Model | Layers scanned | Massive activations | Layers with massive | Layers with channel-wise outliers |
|---|---|---|---|---|
| MVSplat | 176 | 0 | 0 | 32 |
| DepthSplat | 231 | 0 | 0 | 19 |
| AnySplat | 370 | 2919 | 2 | 159 |
| ReSplat | 308 | 3570 | 4 | 26 |

## Caveats

- fp8 is simulated on the A100: its accuracy numbers are real, its VRAM and wall time are not.
- torchao's dynamic int8 is slower than FP32 everywhere (about 2.3 ms fixed overhead per
  call), so int8 wall times show no speedup at these sizes.
- AnySplat runs its aggregator in bf16 by design, so its "FP32" baseline is partly bf16 and
  "fp16" on those blocks swaps one 16-bit format for another. Repeat FP32 runs agree to about
  120 dB PSNR (bit-identical with deterministic algorithms; see `determinism/`), so its
  differences are real effects, not noise.
- AnySplat's absolute PSNR is low because it is pose-free; compare it with its own baseline.
- ReSplat runs with mixed precision off (upstream uses bf16 autocast) so its baseline is FP32.
- DepthSplat's DINOv2 (`encoder.depth_predictor.pretrained`) activation memory reads 0: the
  model calls those blocks without going through the module's forward hooks.
