"""Measure timing, peak VRAM, PSNR, and LPIPS for a base or quantized model.

Quantized model (model and experiment come from the YAML):

    python src/evaluate.py --weights ckpt/re10k.ckpt --config configs/mvsplat.yaml

Base model:

    python src/evaluate.py --weights ckpt/re10k.ckpt --model mvsplat --experiment re10k

Works with checkouts under src/models that use the MVSplat / pixelSplat /
DepthSplat layout. Scenes come from the checkout's test set with its
evaluation view sampler, so base and quantized runs see the same views.

Per scene, encode and render are timed separately with CUDA events. Peak VRAM
is the most memory allocated during encode + render, which includes the
model's weights. The LPIPS network is excluded. PSNR and LPIPS are averaged
over the scene's target views, using the checkout's own metric functions.

With --memory-breakdown, one extra untimed pass on the first scene records the
peak VRAM of each direct child of the encoder and of the decoder. See
memory_breakdown().
"""

from __future__ import annotations

import argparse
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
from quantize import quantize_model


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
def memory_breakdown(model: nn.Module, batch: dict, lpips_bytes: int = 0) -> dict:
    """Peak VRAM of each encoder child and of the decoder for one scene, in MiB.

    Runs one extra, untimed pass with hooks on the encoder's direct children.
    Hooks only fire for ``module(...)`` calls: a child the encoder calls as
    ``child.forward(...)`` is not listed, and the memory it uses counts toward
    ``outside_stages_mib``. The decoder is measured from the end of the encoder
    to the end of the render. ``lpips_bytes`` (the LPIPS scorer loaded by
    ``evaluate``) is subtracted from resident memory and from the peak, as in
    the per-scene results.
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
        "resident_mib": (resident[0] - lpips_bytes) / mib,
        # Most memory each stage needed above what was allocated when it started.
        "stages_mib": {name: extra / mib for name, extra in tracker.extra.items()},
        "peak_mib": (tracker.overall - lpips_bytes) / mib,
        "peak_stage": top,
        # How far the run's peak exceeds the highest peak seen inside any stage;
        # nonzero means the peak happened in code no hook covers.
        "outside_stages_mib": (tracker.overall - tracker.absolute[top]) / mib,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    batches,
    warmup: int,
    splat_dir: Path | None = None,
    breakdown: bool = False,
) -> tuple[list[dict], dict | None]:
    from src.evaluation.metrics import compute_lpips, compute_psnr, get_lpips

    export_ply = None
    if splat_dir is not None:
        try:
            from src.model.ply_export import export_ply
        except ImportError as exc:
            raise SystemExit(f"Cannot export splats: {exc}") from exc

    # Load LPIPS up front and subtract its resident weights from every peak.
    before = torch.cuda.memory_allocated()
    get_lpips(torch.device("cuda"))
    lpips_bytes = torch.cuda.memory_allocated() - before

    results = []
    stage_memory = None
    for index, (scene, batch) in enumerate(batches):
        if index == 0:
            for _ in range(warmup):
                run_scene(model, batch)
            if breakdown:
                # Memory depends on input shapes, not content, so one scene is
                # enough. Its hooks synchronize, so it runs outside the timed pass,
                # and before it, so that pass's outputs are not counted.
                stage_memory = memory_breakdown(model, batch, lpips_bytes)
        out = run_scene(model, batch, export_splat=splat_dir is not None)
        if splat_dir is not None and export_ply is not None:
            ply_path = splat_dir / f"{scene}.ply"
            export_ply(*out["splat"], ply_path)
        results.append(
            {
                "scene": scene,
                "psnr": compute_psnr(out["gt"], out["pred"]).mean().item(),
                "lpips": compute_lpips(out["gt"], out["pred"]).mean().item(),
                "encode_ms": out["encode_ms"],
                "render_ms": out["render_ms"],
                "peak_vram_mb": (out["peak_bytes"] - lpips_bytes) / 2**20,
            }
        )
        print(
            f"[{index + 1}] {scene}  psnr {results[-1]['psnr']:.2f}  "
            f"lpips {results[-1]['lpips']:.3f}  encode {out['encode_ms']:.1f} ms  "
            f"render {out['render_ms']:.1f} ms"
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
        "encode_ms": mean("encode_ms"),
        "render_ms": mean("render_ms"),
        "peak_vram_mb": max(row["peak_vram_mb"] for row in per_scene),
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
    args = parser.parse_args()

    if args.config is not None and (args.model or args.experiment):
        parser.error("--model and --experiment come from --config; pass one or the other")
    if args.config is None and not (args.model and args.experiment):
        parser.error("pass --config, or both --model and --experiment for the base model")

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

    model, root, experiment = load(args)
    per_scene, stage_memory = evaluate(
        model,
        test_batches(root, experiment, args.max_scenes),
        args.warmup,
        splat_dir=args.splat_dir,
        breakdown=args.memory_breakdown,
    )
    result = {
        "model": root.name,
        "experiment": experiment,
        "config": None if args.config is None else str(args.config),
        "weights": str(args.weights),
        "gpu": torch.cuda.get_device_name(),
        "scenes": len(per_scene),
        "summary": summarize(per_scene),
        "per_scene": per_scene,
    }
    if stage_memory is not None:
        result["memory_breakdown"] = stage_memory

    print(json.dumps(result["summary"], indent=2))
    if stage_memory is not None:
        print(json.dumps(stage_memory, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
