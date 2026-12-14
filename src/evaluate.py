"""Measure timing, peak VRAM, PSNR, LPIPS, and ColorVideoVDP JOD (JND).

Quantized model (model and experiment come from the YAML):

    python src/evaluate.py --weights ckpt/re10k.ckpt --config configs/mvsplat.yaml

Quantized vs FP32 baseline comparison (adds quant_vs_fp32 JOD and GT deltas):

    python src/evaluate.py --weights ckpt/re10k.ckpt --config configs/mvsplat.yaml --compare-fp32

Base model:

    python src/evaluate.py --weights ckpt/re10k.ckpt --model mvsplat --experiment re10k

Works with checkouts under src/models that use the MVSplat / pixelSplat /
DepthSplat layout. Scenes come from the checkout's test set with its
evaluation view sampler, so base and quantized runs see the same views.

Per scene, encode and render are timed separately with CUDA events. Peak VRAM
is the most memory allocated during encode + render, which includes the
model's weights. Resident metric models (LPIPS and ColorVideoVDP) are excluded.
PSNR, LPIPS, and ColorVideoVDP JOD (--cvvdp-display, default standard_4k) are
averaged over the scene's target views.

With --memory-breakdown, one extra untimed pass on the first scene records the
peak VRAM of each direct child of the encoder and of the decoder. See
memory_breakdown().
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import default_collate

from config import load_config
from harness import find_checkout, load_model
from harness.feedforward import resolve_hydra_experiment
from metrics import DEFAULT_CVVDP_DISPLAY, compute_jod, get_cvvdp
from quantize import quantize_model


_METRIC_RESIDENT_BYTES: dict[tuple[str, str], int] = {}
_CVVDP_WARMED: set[tuple[str, str]] = set()


# Models that load and quantize but whose forward pass this script does not drive.
_UNSUPPORTED = {
    "anysplat": (
        "AnySplat is pose-free: its encoder takes images and predicts the context "
        "poses, and target poses must be predicted with the context views and "
        "scale-aligned before rendering (see src/models/anysplat/src/eval_nvs.py). "
        "run_scene() assumes an encoder that takes posed context views."
    ),
}


def load(args: argparse.Namespace) -> tuple[nn.Module, Path, str]:
    """Return (model on GPU in eval mode, checkout root, Hydra experiment)."""
    if args.config is not None:
        experiment = load_config(args.config)
        model_name, experiment_name = experiment.model_name, experiment.experiment_name
    else:
        model_name, experiment_name = args.model, args.experiment
    reason = _UNSUPPORTED.get(model_name.strip().lower())
    if reason is not None:
        raise SystemExit(f"evaluate.py does not support {model_name!r} yet. {reason}")

    if args.config is not None:
        model = quantize_model(experiment, args.weights, device="cuda")
    else:
        model = load_model(model_name, args.weights, experiment_name).to("cuda")
    model.eval()

    root = find_checkout(model_name.strip().lower())
    if root is None:
        raise SystemExit(
            f"evaluate.py needs a checkout under src/models for {model_name!r}."
        )
    return model, root, resolve_hydra_experiment(root, experiment_name)


def test_batches(root: Path, experiment: str, max_scenes: int | None):
    """Yield (scene name, batch on GPU) for the checkout's test scenes."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    # load() put this checkout's `src` package on sys.path.
    from src.config import load_typed_root_config
    from src.dataset import get_dataset

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(root / "config")):
        cfg_dict = compose(
            "main",
            overrides=[
                f"+experiment={experiment}",
                "mode=test",
                "wandb.mode=disabled",
                "dataset/view_sampler=evaluation",
            ],
        )
    cfg = load_typed_root_config(cfg_dict)

    # Dataset roots and evaluation index paths are relative to the checkout.
    os.chdir(root)
    for count, example in enumerate(get_dataset(cfg.dataset, "test", None)):
        if max_scenes is not None and count >= max_scenes:
            return
        yield example["scene"], to_cuda(default_collate([example]))


def to_cuda(value):
    if torch.is_tensor(value):
        return value.to("cuda", non_blocking=True)
    if isinstance(value, dict):
        return {key: to_cuda(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_cuda(item) for item in value]
    return value


def run_scene(model: nn.Module, batch: dict, *, export_splat: bool = False) -> dict:
    """Encode and render one scene. Returns predictions, ground truth, timing, VRAM."""
    batch = model.data_shim(batch)
    context, target = batch["context"], batch["target"]
    _, _, _, h, w = target["image"].shape
    start, encoded, rendered = (torch.cuda.Event(enable_timing=True) for _ in range(3))

    encoder_kwargs: dict = {"deterministic": False}
    visualization_dump: dict | None = None
    if export_splat:
        if "visualization_dump" not in inspect.signature(model.encoder.forward).parameters:
            raise SystemExit(
                f"Cannot export splats: {type(model.encoder).__name__}.forward "
                "does not accept visualization_dump."
            )
        visualization_dump = {}
        encoder_kwargs["visualization_dump"] = visualization_dump

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start.record()
    encoder_out = model.encoder(context, 0, **encoder_kwargs)
    encoded.record()
    gaussians = encoder_out["gaussians"] if isinstance(encoder_out, dict) else encoder_out
    output = model.decoder.forward(
        gaussians,
        target["extrinsics"],
        target["intrinsics"],
        target["near"],
        target["far"],
        (h, w),
    )
    rendered.record()
    torch.cuda.synchronize()

    result = {
        "pred": output.color[0],
        "gt": target["image"][0],
        "encode_ms": start.elapsed_time(encoded),
        "render_ms": encoded.elapsed_time(rendered),
        "peak_bytes": torch.cuda.max_memory_allocated(),
    }
    if export_splat:
        assert visualization_dump is not None
        if "scales" not in visualization_dump or "rotations" not in visualization_dump:
            raise SystemExit(
                f"Cannot export splats: {type(model.encoder).__name__} did not "
                "populate scales and rotations in visualization_dump."
            )
        result["splat"] = (
            context["extrinsics"][0, 0],
            gaussians.means[0],
            visualization_dump["scales"][0],
            visualization_dump["rotations"][0],
            gaussians.harmonics[0],
            gaussians.opacities[0],
        )
    return result


class _StagePeaks:
    """Peak memory per stage, for a run whose stages execute one after another.

    Each stage resets CUDA's peak counter on entry and reads it on exit, so the
    stages must not nest. The peak of the whole run is kept separately, from
    readings taken just before each reset.
    """

    def __init__(self) -> None:
        self.overall = 0  # peak of the whole run, in bytes
        self.extra: dict[str, int] = {}  # largest peak above entry over a stage's calls
        self.absolute: dict[str, int] = {}  # largest peak while the stage ran
        self._entry = 0

    def _fold(self) -> None:
        torch.cuda.synchronize()
        self.overall = max(self.overall, torch.cuda.max_memory_allocated())

    def start(self, name: str) -> None:
        self._fold()
        self._entry = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

    def stop(self, name: str) -> None:
        self._fold()
        peak = torch.cuda.max_memory_allocated()
        self.extra[name] = max(self.extra.get(name, 0), peak - self._entry)
        self.absolute[name] = max(self.absolute.get(name, 0), peak)


@torch.no_grad()
def memory_breakdown(model: nn.Module, batch: dict, metric_bytes: int = 0) -> dict:
    """Peak VRAM of each encoder child and of the decoder for one scene, in MiB.

    Runs one extra, untimed pass with hooks on the encoder's direct children.
    Hooks only fire for ``module(...)`` calls: a child the encoder calls as
    ``child.forward(...)`` is not listed, and the memory it uses counts toward
    ``outside_stages_mib``. The decoder is measured from the end of the encoder
    to the end of the render. ``metric_bytes`` (the LPIPS and ColorVideoVDP
    scorers loaded by ``evaluate``) is subtracted from resident memory and from
    the peak, as in the per-scene results.
    """
    tracker = _StagePeaks()
    resident: list[int] = []
    handles = []

    def encoder_started(_module, _inputs):
        resident.append(torch.cuda.memory_allocated())

    def encoder_finished(_module, _inputs, _output):
        tracker.start("decoder")

    handles.append(model.encoder.register_forward_pre_hook(encoder_started))
    handles.append(model.encoder.register_forward_hook(encoder_finished))
    for name, child in model.encoder.named_children():
        stage = f"encoder.{name}"
        handles.append(child.register_forward_pre_hook(lambda *_, s=stage: tracker.start(s)))
        handles.append(child.register_forward_hook(lambda *_, s=stage: tracker.stop(s)))
    try:
        run_scene(model, batch)
        tracker.stop("decoder")
    finally:
        for handle in handles:
            handle.remove()

    mib = 2**20
    top = max(tracker.absolute, key=tracker.absolute.get)
    return {
        "resident_mib": (resident[0] - metric_bytes) / mib,
        # Most memory each stage needed above what was allocated when it started.
        "stages_mib": {name: extra / mib for name, extra in tracker.extra.items()},
        "peak_mib": (tracker.overall - metric_bytes) / mib,
        "peak_stage": top,
        # How far the run's peak exceeds the highest peak seen inside any stage;
        # nonzero means the peak happened in code no hook covers.
        "outside_stages_mib": (tracker.overall - tracker.absolute[top]) / mib,
    }


def _metric_cache_key(device: torch.device, cvvdp_display: str) -> tuple[str, str]:
    index = torch.cuda.current_device() if device.index is None else device.index
    return (f"{device.type}:{index}", cvvdp_display)


def _ensure_metric_models(device: torch.device, cvvdp_display: str) -> int:
    from src.evaluation.metrics import get_lpips

    key = _metric_cache_key(device, cvvdp_display)
    if key not in _METRIC_RESIDENT_BYTES:
        before = torch.cuda.memory_allocated(device)
        get_lpips(device)
        get_cvvdp(device, cvvdp_display)
        torch.cuda.synchronize(device)
        _METRIC_RESIDENT_BYTES[key] = max(0, torch.cuda.memory_allocated(device) - before)
    return _METRIC_RESIDENT_BYTES[key]


def _warmup_cvvdp_buffers(
    device: torch.device,
    cvvdp_display: str,
    image_hw: tuple[int, int],
) -> int:
    key = _metric_cache_key(device, cvvdp_display)
    if key not in _CVVDP_WARMED:
        before = torch.cuda.memory_allocated(device)
        h, w = image_hw
        dummy = torch.zeros((1, 3, h, w), device=device, dtype=torch.float32)
        compute_jod(dummy, dummy, display_name=cvvdp_display)
        del dummy
        torch.cuda.synchronize(device)
        _METRIC_RESIDENT_BYTES[key] = _METRIC_RESIDENT_BYTES.get(key, 0) + max(
            0, torch.cuda.memory_allocated(device) - before
        )
        _CVVDP_WARMED.add(key)
    return _METRIC_RESIDENT_BYTES[key]


def get_metric_resident_bytes(device: torch.device, cvvdp_display: str) -> int:
    """Return tracked GPU resident bytes for cached LPIPS and ColorVideoVDP models."""
    return _METRIC_RESIDENT_BYTES.get(_metric_cache_key(device, cvvdp_display), 0)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    batches,
    warmup: int,
    splat_dir: Path | None = None,
    breakdown: bool = False,
    cvvdp_display: str = DEFAULT_CVVDP_DISPLAY,
    preds_out: list[tuple[str, torch.Tensor]] | None = None,
) -> tuple[list[dict], dict | None]:
    from src.evaluation.metrics import compute_lpips, compute_psnr

    export_ply = None
    if splat_dir is not None:
        try:
            from src.model.ply_export import export_ply
        except ImportError as exc:
            raise SystemExit(f"Cannot export splats: {exc}") from exc

    device = torch.device("cuda")
    # Load LPIPS and ColorVideoVDP up front and subtract their resident bytes from peaks.
    metric_bytes = _ensure_metric_models(device, cvvdp_display)

    results = []
    stage_memory = None
    for index, (scene, batch) in enumerate(batches):
        if index == 0:
            _, _, _, h, w = batch["target"]["image"].shape
            metric_bytes = _warmup_cvvdp_buffers(device, cvvdp_display, (h, w))
            for _ in range(warmup):
                run_scene(model, batch)
            if breakdown:
                # Memory depends on input shapes, not content, so one scene is
                # enough. Its hooks synchronize, so it runs outside the timed pass,
                # and before it, so that pass's outputs are not counted.
                stage_memory = memory_breakdown(model, batch, metric_bytes)
        out = run_scene(model, batch, export_splat=splat_dir is not None)
        if splat_dir is not None and export_ply is not None:
            ply_path = splat_dir / f"{scene}.ply"
            export_ply(*out["splat"], ply_path)
        if preds_out is not None:
            preds_out.append((scene, out["pred"].detach().cpu()))
        results.append(
            {
                "scene": scene,
                "psnr": compute_psnr(out["gt"], out["pred"]).mean().item(),
                "lpips": compute_lpips(out["gt"], out["pred"]).mean().item(),
                "jod": compute_jod(
                    out["gt"], out["pred"], display_name=cvvdp_display
                ).mean().item(),
                "encode_ms": out["encode_ms"],
                "render_ms": out["render_ms"],
                "peak_vram_mb": (out["peak_bytes"] - metric_bytes) / 2**20,
            }
        )
        print(
            f"[{index + 1}] {scene}  psnr {results[-1]['psnr']:.2f}  "
            f"lpips {results[-1]['lpips']:.3f}  jod {results[-1]['jod']:.2f}  "
            f"encode {out['encode_ms']:.1f} ms  render {out['render_ms']:.1f} ms"
        )
    return results, stage_memory


def summarize(per_scene: list[dict]) -> dict:
    if not per_scene:
        raise SystemExit("No test scenes were evaluated.")

    def mean(key: str) -> float:
        return sum(row[key] for row in per_scene) / len(per_scene)

    return {
        "psnr": mean("psnr"),
        "lpips": mean("lpips"),
        "jod": mean("jod"),
        "encode_ms": mean("encode_ms"),
        "render_ms": mean("render_ms"),
        "peak_vram_mb": max(row["peak_vram_mb"] for row in per_scene),
    }


def summarize_fp32_comparison(per_scene: list[dict]) -> dict:
    if not per_scene:
        raise SystemExit("No test scenes were evaluated for FP32 comparison.")

    def mean_nested(group: str, key: str) -> float:
        return sum(row[group][key] for row in per_scene) / len(per_scene)

    return {
        "fp32_vs_gt": summarize([row["fp32_vs_gt"] for row in per_scene]),
        "quant_vs_fp32": {
            "jod": mean_nested("quant_vs_fp32", "jod"),
            "jod_loss": mean_nested("quant_vs_fp32", "jod_loss"),
            "psnr": mean_nested("quant_vs_fp32", "psnr"),
            "lpips": mean_nested("quant_vs_fp32", "lpips"),
        },
        "delta_vs_gt": {
            "psnr": mean_nested("delta_vs_gt", "psnr"),
            "lpips": mean_nested("delta_vs_gt", "lpips"),
            "jod": mean_nested("delta_vs_gt", "jod"),
        },
    }


@torch.no_grad()
def evaluate_fp32_comparison(
    fp32_model: nn.Module,
    batches,
    quant_per_scene: list[dict],
    quant_preds: list[tuple[str, torch.Tensor]],
    warmup: int,
    cvvdp_display: str = DEFAULT_CVVDP_DISPLAY,
    metric_bytes: int | None = None,
) -> dict:
    from src.evaluation.metrics import compute_lpips, compute_psnr

    if len(quant_per_scene) != len(quant_preds):
        raise ValueError(
            "quant_per_scene and quant_preds must have equal length; "
            f"got {len(quant_per_scene)} vs {len(quant_preds)}."
        )

    device = torch.device("cuda")
    if metric_bytes is None:
        metric_bytes = get_metric_resident_bytes(device, cvvdp_display)

    comparison_per_scene: list[dict] = []
    for index, (scene, batch) in enumerate(batches):
        if index >= len(quant_per_scene):
            raise RuntimeError(
                f"FP32 comparison received more scenes than Pass 1 ({len(quant_per_scene)})."
            )
        quant_row = quant_per_scene[index]
        quant_scene, quant_pred_cpu = quant_preds[index]
        if scene != quant_scene:
            raise RuntimeError(
                f"Scene order mismatch at index {index}: Pass 1 had {quant_scene!r}, "
                f"Pass 2 got {scene!r}."
            )

        if index == 0:
            for _ in range(warmup):
                run_scene(fp32_model, batch)

        out = run_scene(fp32_model, batch)
        fp32_row = {
            "psnr": compute_psnr(out["gt"], out["pred"]).mean().item(),
            "lpips": compute_lpips(out["gt"], out["pred"]).mean().item(),
            "jod": compute_jod(
                out["gt"], out["pred"], display_name=cvvdp_display
            ).mean().item(),
            "encode_ms": out["encode_ms"],
            "render_ms": out["render_ms"],
            "peak_vram_mb": (out["peak_bytes"] - metric_bytes) / 2**20,
        }

        quant_pred = quant_pred_cpu.to(device)
        quant_vs_fp32_jod = compute_jod(
            out["pred"], quant_pred, display_name=cvvdp_display
        ).mean().item()
        quant_vs_fp32 = {
            "jod": quant_vs_fp32_jod,
            "jod_loss": max(0.0, 10.0 - quant_vs_fp32_jod),
            "psnr": compute_psnr(out["pred"], quant_pred).mean().item(),
            "lpips": compute_lpips(out["pred"], quant_pred).mean().item(),
        }
        del quant_pred

        delta_vs_gt = {
            "psnr": quant_row["psnr"] - fp32_row["psnr"],
            "lpips": quant_row["lpips"] - fp32_row["lpips"],
            "jod": quant_row["jod"] - fp32_row["jod"],
        }
        comparison_per_scene.append(
            {
                "scene": scene,
                "fp32_vs_gt": fp32_row,
                "quant_vs_fp32": quant_vs_fp32,
                "delta_vs_gt": delta_vs_gt,
            }
        )
        print(
            f"[fp32 {index + 1}] {scene}  fp32_jod {fp32_row['jod']:.2f}  "
            f"quant_vs_fp32_jod {quant_vs_fp32['jod']:.2f}  "
            f"jod_loss {quant_vs_fp32['jod_loss']:.3f}"
        )

    if len(comparison_per_scene) != len(quant_per_scene):
        raise RuntimeError(
            f"FP32 comparison evaluated {len(comparison_per_scene)} scenes, "
            f"expected {len(quant_per_scene)}."
        )

    return {
        "summary": summarize_fp32_comparison(comparison_per_scene),
        "per_scene": comparison_per_scene,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="quantization YAML; omit for the base model")
    parser.add_argument("--model", help="model name, for a base-model run")
    parser.add_argument("--experiment", help="experiment name, for a base-model run")
    parser.add_argument("--max-scenes", type=int)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--out", type=Path, help="write results to this JSON file")
    parser.add_argument(
        "--splat-dir",
        type=Path,
        help="directory to write per-scene .ply splat files (<scene>.ply)",
    )
    parser.add_argument(
        "--memory-breakdown",
        action="store_true",
        help="also report peak VRAM per encoder stage and the decoder, from one "
        "extra untimed pass on the first scene",
    )
    parser.add_argument(
        "--cvvdp-display",
        default=DEFAULT_CVVDP_DISPLAY,
        help=f"ColorVideoVDP display profile (default: {DEFAULT_CVVDP_DISPLAY})",
    )
    parser.add_argument(
        "--compare-fp32",
        action="store_true",
        help="also evaluate the unquantized FP32 baseline and compute quant-vs-FP32 JOD",
    )
    args = parser.parse_args()

    if args.config is not None and (args.model or args.experiment):
        parser.error("--model and --experiment come from --config; pass one or the other")
    if args.config is None and not (args.model and args.experiment):
        parser.error("pass --config, or both --model and --experiment for the base model")
    if args.compare_fp32 and args.config is None:
        parser.error("--compare-fp32 requires --config")

    # The dataset is read from inside the checkout, so pin paths down first.
    args.weights = args.weights.resolve()
    if args.config is not None:
        args.config = args.config.resolve()
    if args.out is not None:
        args.out = args.out.resolve()
    if args.splat_dir is not None:
        args.splat_dir = args.splat_dir.resolve()
    return args


def main() -> None:
    args = parse_args()
    torch.set_float32_matmul_precision("high")  # matches MVSplat's src/main.py

    quant_preds: list[tuple[str, torch.Tensor]] | None = [] if args.compare_fp32 else None
    model, root, experiment = load(args)
    per_scene, stage_memory = evaluate(
        model,
        test_batches(root, experiment, args.max_scenes),
        args.warmup,
        splat_dir=args.splat_dir,
        breakdown=args.memory_breakdown,
        cvvdp_display=args.cvvdp_display,
        preds_out=quant_preds,
    )
    result: dict = {
        "model": root.name,
        "experiment": experiment,
        "config": None if args.config is None else str(args.config),
        "weights": str(args.weights),
        "gpu": torch.cuda.get_device_name(),
        "cvvdp_display": args.cvvdp_display,
        "scenes": len(per_scene),
        "summary": summarize(per_scene),
        "per_scene": per_scene,
    }
    if stage_memory is not None:
        result["memory_breakdown"] = stage_memory

    if args.compare_fp32:
        assert quant_preds is not None
        experiment_cfg = load_config(args.config)
        del model
        gc.collect()
        torch.cuda.empty_cache()

        fp32_model = load_model(
            experiment_cfg.model_name,
            args.weights,
            experiment_cfg.experiment_name,
        ).to("cuda")
        fp32_model.eval()
        metric_bytes = get_metric_resident_bytes(
            torch.device("cuda"), args.cvvdp_display
        )
        fp32_comparison = evaluate_fp32_comparison(
            fp32_model,
            test_batches(root, experiment, args.max_scenes),
            per_scene,
            quant_preds,
            args.warmup,
            cvvdp_display=args.cvvdp_display,
            metric_bytes=metric_bytes,
        )
        result["fp32_comparison"] = fp32_comparison

    print(json.dumps(result["summary"], indent=2))
    if "fp32_comparison" in result:
        print(json.dumps(result["fp32_comparison"]["summary"], indent=2))
    if stage_memory is not None:
        print(json.dumps(stage_memory, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
