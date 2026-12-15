# quant-splat

Post-training quantization (PTQ) and evaluation harness for feed-forward 3D Gaussian Splatting (3DGS) models using [TorchAO](https://github.com/pytorch/ao).

`quant-splat` lets you define mixed-precision quantization rules per module in YAML—keeping geometry-critical modules (e.g. cost volume, depth prediction, Gaussian parameter heads) in FP32 while quantizing selected layers (e.g. multi-view transformer projections)—and benchmark accuracy, latency, and peak VRAM against the FP32 baseline.

## Repository Structure

```text
quant-splat/
├── configs/
│   ├── depthsplat.yaml    # Example mixed-precision PTQ config for DepthSplat (RE10K)
│   ├── mvsplat.yaml       # Example mixed-precision PTQ config for MVSplat (RE10K)
│   ├── anysplat.yaml      # Mixed-precision PTQ config for AnySplat (VGGT backbone)
│   └── resplat.yaml       # Mixed-precision PTQ config for ReSplat (RE10K, 2 views)
├── docs/
│   └── anysplat_quantization.md  # Static memory / FLOP analysis of AnySplat
├── tools/
│   └── anysplat_budget.py # Dependency-free VRAM / FLOP estimator behind that analysis
├── src/
│   ├── config.py          # YAML config loader -> torchao.quantization.FqnToConfig
│   ├── quant_tree.py      # Nested quantization tree: parsing and resolution against a model
│   ├── metrics.py         # Perceptual ColorVideoVDP JOD (JND) metric wrapper
│   ├── quantize.py        # Programmatic entry point: quantize_model()
│   ├── evaluate.py        # Evaluation CLI (PSNR, LPIPS, JOD, encode/render ms, peak VRAM)
│   ├── harness/           # Model discovery, Hydra composition, and checkpoint loading
│   │   └── anysplat.py    # Registered loader for AnySplat
│   └── models/
│       ├── depthsplat/    # DepthSplat checkout (uv workspace member)
│       ├── mvsplat/       # MVSplat checkout (uv workspace member)
│       ├── anysplat/      # AnySplat checkout (uv workspace member)
│       └── resplat/       # ReSplat checkout (uv workspace member)
├── tests/                 # Unit tests (quantization tree, metrics)
├── outputs/               # Saved evaluation JSON reports
└── pyproject.toml         # uv workspace and PyTorch CUDA 13.4 dependency config
```

## Prerequisites

- **Python**: 3.12+ (see `.python-version`)
- **Package manager**: [uv](https://docs.astral.sh/uv/)
- **Hardware**: NVIDIA GPU with CUDA support (`pyproject.toml` is configured for PyTorch CUDA 13.4 wheels)

## Setup

1. **Install dependencies** (creates `.venv`, installs workspace members including vendored `dinov2`, and builds `diff-gaussian-rasterization`):

   ```bash
   uv sync
   ```

2. **Download pretrained weights and datasets**:

   - **MVSplat** (see `src/models/mvsplat/README.md` for download links):
     - Place checkpoints in `src/models/mvsplat/checkpoints/` (e.g., `src/models/mvsplat/checkpoints/re10k.ckpt`).
     - Place datasets in `src/models/mvsplat/datasets/` (e.g., `src/models/mvsplat/datasets/re10k/`).
   - **DepthSplat** (see `src/models/depthsplat/MODEL_ZOO.md` and `src/models/depthsplat/DATASETS.md` for download links):
     - Place checkpoints in `src/models/depthsplat/pretrained/` (e.g., `src/models/depthsplat/pretrained/depthsplat-gs-small-re10k-256x256-view2-cfeab6b1.pth`).
     - Place or symlink datasets in `src/models/depthsplat/datasets/` (e.g., `src/models/depthsplat/datasets/re10k/`).

3. **Download pretrained weights** for AnySplat (2.9 GB) from [lhjiang/anysplat](https://huggingface.co/lhjiang/anysplat):

   ```bash
   uv run hf download lhjiang/anysplat model.safetensors config.json \
     --local-dir src/models/anysplat/checkpoints
   ```

   The loader builds the encoder without downloading facebook/VGGT-1B, since every VGGT tensor it keeps is in the AnySplat checkpoint.

4. **Pre-build the `gsplat` CUDA extension (one-time, for AnySplat)**:

   AnySplat renders Gaussians with `gsplat`, whose PyPI wheel compiles its CUDA extension lazily on first use (~3–4 minutes). Run this once on a GPU machine/node with `nvcc` available (use `uv run` so `.venv/bin/ninja` is on `PATH`):

   ```bash
   uv run --no-sync python -c "from gsplat.cuda import _backend; print(_backend._C)"
   ```

   PyTorch caches the compiled `gsplat_cuda.so` in `~/.cache/torch_extensions/<py>_<cu>/gsplat_cuda/`, so subsequent runs reuse it immediately and do **not** recompile (it only rebuilds if the cache is deleted, or if you switch Python/PyTorch/CUDA versions or GPU architectures).

   **HPC / multi-node notes:**
   - Load your CUDA toolkit module (`module load cuda`) before `uv sync` and before the one-time `gsplat` build.
   - If `$HOME` is quota-limited or read-only on compute nodes, point `TORCH_EXTENSIONS_DIR` to a persistent scratch/project directory in both the pre-build step and your job scripts:
     ```bash
     export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_extensions
     ```
   - If your cluster mixes GPU architectures (e.g., A100 `8.0` and H100 `9.0`), set `TORCH_CUDA_ARCH_LIST="8.0;9.0"` when pre-building so one cached binary works across nodes.
   - Run `uv sync` and weight downloads on a node with internet access, then use `uv run --no-sync python ...` on offline compute nodes.

## Running the Code

Run commands from the repository root using `uv run python ...` (or `.venv/bin/python ...` / `uv run --no-sync python ...` if running offline after `uv sync`).

### 1. Validate / Inspect a Quantization Config

Verify that an experiment YAML parses cleanly and list its entries:

```bash
uv run python src/config.py configs/mvsplat.yaml
```

Add `--weights` to also build the model (on CPU), check every path against its modules, and show how many `nn.Linear` modules each entry decides:

```bash
uv run python src/config.py configs/mvsplat.yaml --weights src/models/mvsplat/checkpoints/re10k.ckpt
```

Omitting the path defaults to `configs/mvsplat.yaml`.

### 2. Evaluate a Quantized Model

Measure PSNR, LPIPS, ColorVideoVDP JOD (Just-Objectionable-Difference / JND), encode latency, render latency, and peak VRAM on the test split using a quantization YAML (`model_name` and `experiment_name` are read from the config):

```bash
# MVSplat
uv run python src/evaluate.py \
  --weights src/models/mvsplat/checkpoints/re10k.ckpt \
  --config configs/mvsplat.yaml \
  --out outputs/mvsplat_w8a8.json

# DepthSplat
uv run python src/evaluate.py \
  --weights src/models/depthsplat/pretrained/depthsplat-gs-small-re10k-256x256-view2-cfeab6b1.pth \
  --config configs/depthsplat.yaml \
  --out outputs/depthsplat_w8a8.json
```

### 3. Evaluate the FP32 Baseline

Omit `--config` and pass `--model` and `--experiment` directly to benchmark the unquantized model on the exact same evaluation views:

```bash
# MVSplat
uv run python src/evaluate.py \
  --weights src/models/mvsplat/checkpoints/re10k.ckpt \
  --model mvsplat \
  --experiment re10k \
  --out outputs/mvsplat_fp32.json

# DepthSplat
uv run python src/evaluate.py \
  --weights src/models/depthsplat/pretrained/depthsplat-gs-small-re10k-256x256-view2-cfeab6b1.pth \
  --model depthsplat \
  --experiment re10k \
  --out outputs/depthsplat_fp32.json
```

Compare a quantized config directly against the unquantized FP32 baseline on the same views (adds `quant_vs_fp32` JOD/JOD-loss and `delta_vs_gt`):

```bash
uv run python src/evaluate.py \
  --weights src/models/mvsplat/checkpoints/re10k.ckpt \
  --config configs/mvsplat.yaml \
  --compare-fp32 \
  --out outputs/mvsplat_w8a8_vs_fp32.json
```

### 4. Exporting `.ply` Splat Files

Pass `--splat-dir` to export per-scene 3D Gaussian `.ply` files (`<scene>.ply`). This works for both quantized configs and baseline FP32 runs:

```bash
# Quantized model splats
uv run python src/evaluate.py \
  --weights src/models/mvsplat/checkpoints/re10k.ckpt \
  --config configs/mvsplat.yaml \
  --splat-dir outputs/splats/mvsplat_w8a8

# Baseline FP32 splats
uv run python src/evaluate.py \
  --weights src/models/mvsplat/checkpoints/re10k.ckpt \
  --model mvsplat \
  --experiment re10k \
  --splat-dir outputs/splats/mvsplat_fp32
```

### 5. Quick Smoke Test

Use `--max-scenes` to run a fast check on a subset of scenes:

```bash
uv run python src/evaluate.py \
  --weights src/models/mvsplat/checkpoints/re10k.ckpt \
  --config configs/mvsplat.yaml \
  --max-scenes 1 \
  --out outputs/mvsplat_w8a8_smoke.json
```

### `src/evaluate.py` CLI Options

| Flag | Required | Default | Description |
| --- | --- | --- | --- |
| `--weights` | Yes | — | Path to a state dict or Lightning `.ckpt` file |
| `--config` | Conditional | `None` | Path to a quantization YAML (mutually exclusive with `--model` / `--experiment`) |
| `--model` | Conditional | `None` | Model name for a base FP32 run (requires `--experiment`) |
| `--experiment` | Conditional | `None` | Hydra experiment name for a base FP32 run (requires `--model`) |
| `--max-scenes` | No | All scenes | Maximum number of test scenes to evaluate |
| `--warmup` | No | `5` | Number of warmup iterations on the first scene before timing |
| `--out` | No | `None` | Path to write summary and per-scene metrics as JSON |
| `--splat-dir` | No | `None` | Directory to write per-scene `.ply` splat files (`<scene>.ply`) |
| `--memory-breakdown` | No | off | Also report peak VRAM per encoder stage and the decoder (`memory_breakdown` in the JSON), from one extra untimed pass on the first scene |
| `--cvvdp-display` | No | `standard_4k` | ColorVideoVDP display profile used for `jod` computation |
| `--compare-fp32` | No | off | With `--config`, also run the FP32 baseline on the same scenes and report `quant_vs_fp32` JOD/PSNR/LPIPS and `delta_vs_gt` |
| `--data-dir` | No | `src/models/anysplat/examples/vrnerf/riverview` | Image directory (or parent directory of scene folders) for pose-free AnySplat evaluation |
| `--llffhold` | No | `4` | Hold out every Nth image as a target view for pose-free AnySplat evaluation |
| `--max-views` | No | All views | Optional cap on total views loaded per scene (evenly subsampled) for AnySplat evaluation |

### 6. Programmatic Quantization API

To load and quantize a checkpoint in Python:

```python
import sys
sys.path.insert(0, "src")

from quantize import quantize_model

model = quantize_model(
    config="configs/mvsplat.yaml",
    weights="src/models/mvsplat/checkpoints/re10k.ckpt",
    device="cuda",
)
```

### 7. AnySplat

AnySplat loads and quantizes through the same API:

```python
model = quantize_model(
    config="configs/anysplat.yaml",
    weights="src/models/anysplat/checkpoints/model.safetensors",
    device="cuda",
)
```

`evaluate.py` also drives AnySplat using its pose-free NVS evaluation flow (context encoding + joint context/target pose estimation + scale alignment before rendering with `gsplat`):

```bash
# Baseline AnySplat
uv run python src/evaluate.py \
  --weights src/models/anysplat/checkpoints/model.safetensors \
  --model anysplat \
  --experiment dl3dv \
  --llffhold 4

# Quantized AnySplat compared directly against the unquantized baseline
uv run python src/evaluate.py \
  --weights src/models/anysplat/checkpoints/model.safetensors \
  --config configs/anysplat.yaml \
  --compare-fp32 \
  --llffhold 4 \
  --out outputs/anysplat_w8a8_vs_fp32.json
```

`docs/anysplat_quantization.md` covers where AnySplat's memory goes and which quantization choices pay off.

### 7b. ReSplat

[ReSplat](https://github.com/cvg/resplat) (ECCV 2026) predicts an initial set of Gaussians with a DepthSplat-style network, then refines them for a few steps with a small recurrent network fed by the rendering error on the context views. We evaluate `resplat-base-re10k-256x256-view2-b90d1b53.pth` (223M parameters, 2 refinement steps) on the same RE10K test scenes as MVSplat and DepthSplat:

```bash
mkdir -p src/models/resplat/pretrained
hf download haofeixu/resplat resplat-base-re10k-256x256-view2-b90d1b53.pth --local-dir src/models/resplat/pretrained
ln -s "$(readlink -f src/models/mvsplat/datasets/re10k)" src/models/resplat/datasets/re10k

uv run python src/evaluate.py --model resplat --experiment re10k_view2 \
  --weights src/models/resplat/pretrained/resplat-base-re10k-256x256-view2-b90d1b53.pth
```

The `re10k_view2` experiment is the authors' RE10K evaluation command with mixed precision turned off, so the baseline is FP32 like the other models' (upstream runs these parts under bf16 autocast). Encoding time includes the refinement steps, and each run also reports `psnr_steps`, the PSNR after 0, 1 and 2 refinement steps. Its kNN extension (`pointops`) is built by `uv sync` with the pip CUDA toolkit, and rendering uses the same `gsplat` build as AnySplat.

### 8. Per-Module Precision Sweep

`tools/sweep.py` quantizes one part of a model at a time (everything else stays FP32) at fp16, fp8 and int8, and records PSNR / LPIPS / JOD (vs. ground truth and vs. the FP32 renders), encode / render wall time, peak VRAM, and the target's weight bytes vs. peak activation memory. Targets are the encoder's modules that hold `nn.Linear`s, split down to `--target-depth` levels (default 3; raise it for per-layer targets), plus `cost_volume` / `cost_volume_unchunked` (the cost volume computed 16 depth candidates at a time, or all at once; both also run at fp32 through the same code, so precision and chunking can be told apart), `fp32_repeat` (the unmodified model again, to measure run-to-run noise), `all_linear` and `all`. ReSplat uses a named target list instead, including `recurrent` (the whole refinement network). List them first:

```bash
uv run python tools/sweep.py --model depthsplat --experiment re10k \
  --weights src/models/depthsplat/pretrained/depthsplat-gs-small-re10k-256x256-view2-cfeab6b1.pth \
  --out-dir outputs/sweeps/depthsplat --list-targets
```

Drop `--list-targets` to run. One JSON per run lands in `--out-dir`, combined into `summary.csv`; finished runs are skipped on a rerun. fp8 uses torchao's float8 kernels on GPUs with FP8 tensor cores (compute capability 8.9+) and is simulated elsewhere, e.g. on A100 (`applied_precision: fp8_sim`): its accuracy numbers are real, its VRAM and wall time are not. The cost volume also accepts `fp8` (simulated) in configs.

### 9. Massive Activations and Channel-Wise Outliers

`tools/outliers.py` hooks every Linear (and with `--include-conv`, Conv2d) input of the FP32 model and flags, per activation matrix A (tokens x channels):

- massive activations: `|A_ij| > 300 * mean(|A|)` and `|A_ij| > 50`
- channel-wise outliers: `|mean(A_i)| > 3 * std(A) + mean(|A|)` and `std(A_i) < 0.6`

Thresholds are flags (`--massive-eta`, `--massive-gamma`, `--channel-eta`, `--channel-beta`; `--signed` drops the absolute values). It writes `outliers.json`, `outliers.csv` and 3D |A| plots of the worst layers:

```bash
uv run python tools/outliers.py --model mvsplat --experiment re10k \
  --weights src/models/mvsplat/checkpoints/re10k.ckpt \
  --num-scenes 10 --include-conv --out-dir outputs/outliers/mvsplat
```

On Burst, `tools/burst/sweep.sbatch` runs both for one model (`MODEL=mvsplat|depthsplat|anysplat|resplat`); `tools/burst/sweep_anysplat_determinism.sbatch` repeats AnySplat's FP32 run, with and without PyTorch's deterministic algorithms.

## Writing Quantization Configs

Experiment configs live in `configs/` and require three fields (plus an optional fourth field for cost-volume quantization):

```yaml
model_name: mvsplat
experiment_name: mvsplat_re10k_mixed_backbone_w8a8
cost_volume_quantization: null  # optional: null (fp32), fp16, bf16, int8, or fp8 (simulated)

quantization:
  encoder:
    depth_predictor: null
    gaussian_adapter: null
    backbone:
      backbone: null
      transformer:
        _type: Int8DynamicActivationInt8WeightConfig
        _version: 2
        _data: {}
```

- `model_name`: Matches a checkout under `src/models/<model_name>` or a loader registered with `harness.register_model`.
- `experiment_name`: Resolved against Hydra configs in `src/models/<model_name>/config/experiment/*.yaml` (exact match, or longest matching stem contained in the name—e.g. `mvsplat_re10k_mixed_backbone_w8a8` resolves to `re10k`).
- `cost_volume_quantization` *(optional)*: Quantizes the cost-volume feature warping and correlation (computed chunked over depth candidates to avoid 5D FP32 intermediate spikes). Supported values: `null` (FP32), `fp16`, `bf16`, or `int8`.
- `quantization`: A tree that mirrors the model's modules. Each nesting level is one level of `model.named_modules()`, so `encoder.backbone.transformer` is written `encoder: {backbone: {transformer: ...}}`. Full syntax is in `src/quant_tree.py`.
  - **Values.** A mapping with `_type` is a TorchAO config, decoded with `torchao.core.config.config_from_dict` (`_type`, optional `_version`, `_data`). It applies to **every `nn.Linear` in that subtree**. `null` keeps that subtree's Linears in full precision. Any other mapping lists child modules. Linears under no entry are unchanged.
  - **A node's own config plus overrides.** Use `_config`:

    ```yaml
    transformer:
      _config: *w8a8
      layers:
        5: null          # every Linear in layers.5 stays full precision
    ```

  - **Key shortcuts.** A dotted key spans several levels (`pretrained.blocks: ...`). `"*"` matches any one module name. Ranges and lists (`"0-5"`, `"0,2,8-11"`) match numeric names such as `ModuleList` indices.
  - **Precedence.** The most specific entry wins, regardless of order: deeper beats shallower, and at equal depth a name beats a range or list, which beats `"*"`. Equally specific entries that disagree are an error.
  - **Checked against the model.** A path that names no module is an error that lists the valid children at that level. So is a TorchAO config that ends up applying to no `nn.Linear`. The tree resolves to exact module FQNs passed to `torchao.quantization.FqnToConfig`.
  - **Reuse.** Share a config with YAML anchors: define it at first use (`transformer: &w8a8 {...}`), then refer to it (`blocks: *w8a8`).
  - Common TorchAO types:
    - **W8A8**: `Int8DynamicActivationInt8WeightConfig` (`_data: {}`)
    - **W4A16**: `Int4WeightOnlyConfig` (`_data: {group_size: 128}`)
    - **W4A8**: `Int8DynamicActivationIntxWeightConfig` (`_data: {weight_dtype: {_type: torch.dtype, _data: int4}}`)

Run the tests with `uv run --with pytest pytest tests`.

## Adding Other Models

The harness automatically discovers feed-forward 3DGS checkouts placed under `src/models/<model_name>` that follow the MVSplat / pixelSplat / DepthSplat Hydra layout (`config/main.yaml` and `src/model/model_wrapper.py`). For architectures with a different layout, register a custom loader via `harness.register_model(name, loader)`; `src/harness/anysplat.py` is an example.

Changes made to the vendored AnySplat code (upstream commit `5f5e208`):

- `src/model/encoder/anysplat.py`: `torch_scatter.scatter_add` / `scatter_max` replaced with native `index_add_` / `scatter_reduce_` (no `torch_scatter` wheels for this torch / CUDA).
- `src/model/encoder/heads/head_modules.py`: the `xformers` import is optional (its attention paths are unused by AnySplat).
- Demo-only media (`examples/video/`, `assets/demo_gradio.gif`) is not vendored.

Changes made to the vendored ReSplat code (upstream commit `cae7ddc`):

- `src/model/encoder/unimatch/mv_unimatch.py`: the cost-volume precision / chunking switch (`cost_volume_quant`, `cost_volume_chunk`) ported from our DepthSplat copy.
- `src/model/encoder/pointops/setup.py`: builds with the pip CUDA 13.4 toolkit and no longer imports `distutils`.
- `config/experiment/re10k_view2.yaml` and `pyproject.toml` added.
