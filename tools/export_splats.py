"""Export per-scene ``.ply`` splats from the FP32 model and from fully quantized copies.

For each precision the whole model is quantized the way the sweep's ``all`` target does
it (every Linear, plus the cost volume where the model has one, 16 depth candidates per
chunk), then evaluated with splat export on, so every ``.ply`` comes with its metrics:

    outputs/splats/<model>/<precision>/<scene>.ply
    outputs/splats/<model>/<precision>/metrics.json

``fp32`` is the unmodified model. Usage::

    uv run python tools/export_splats.py --model depthsplat --experiment re10k \\
      --weights src/models/depthsplat/pretrained/<ckpt>.pth \\
      --max-scenes 20 --out-dir outputs/splats/depthsplat

Finished precisions (a ``metrics.json`` with every scene) are skipped on a rerun.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

PRECISIONS = ("fp32", "fp16", "fp8", "int8")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--experiment", required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--precisions", nargs="+", default=list(PRECISIONS), choices=PRECISIONS)
    p.add_argument("--max-scenes", type=int, default=20)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--fp8-mode", default="auto", choices=["auto", "native", "sim"])
    p.add_argument("--cv-chunk", type=int, default=16)
    p.add_argument("--data-dir", type=Path, help="AnySplat image folders")
    p.add_argument("--llffhold", type=int, default=4)
    p.add_argument("--max-views", type=int)
    args = p.parse_args(argv)
    args.model = args.model.strip().lower()
    args.weights = args.weights.resolve()
    args.out_dir = args.out_dir.resolve()
    if args.data_dir is not None:
        args.data_dir = args.data_dir.resolve()
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    torch.set_float32_matmul_precision("high")

    # Our modules first: a failed `import cv2` can leave OpenCV's config.py on sys.path.
    import evaluate as ev
    from harness import find_checkout, load_model
    from harness.feedforward import resolve_hydra_experiment
    from metrics import DEFAULT_CVVDP_DISPLAY
    from precision import apply_precision
    from sweep import (
        ALL,
        COST_VOLUME_APPLIED,
        COST_VOLUME_PRECISIONS,
        DEFAULT_TARGETS,
        TARGET_GROUPS,
        _batches,
        cost_volume_module,
        discover_targets,
        expand_target,
    )

    root = find_checkout(args.model)
    if root is None:
        raise SystemExit(f"no checkout under src/models for {args.model!r}")
    hydra_exp = resolve_hydra_experiment(root, args.experiment)
    args.cvvdp_display = DEFAULT_CVVDP_DISPLAY
    groups = TARGET_GROUPS.get(args.model, {})

    for precision in args.precisions:
        out = args.out_dir / precision
        metrics_path = out / "metrics.json"
        if metrics_path.is_file() and len(json.loads(metrics_path.read_text()).get("per_scene", [])) >= args.max_scenes:
            print(f"[skip] {args.model} {precision}")
            continue
        out.mkdir(parents=True, exist_ok=True)
        print(f"[export] {args.model} {precision} -> {out}", flush=True)

        model = load_model(args.model, args.weights, args.experiment).eval()
        cv = cost_volume_module(model)
        applied, fqns = "fp32", []
        if precision != "fp32":
            module_targets = DEFAULT_TARGETS.get(args.model) or discover_targets(model, 3)
            fqns, _ = expand_target(model, ALL, module_targets, groups)
            model.cuda()
            applied = apply_precision(model, fqns, precision, fp8_mode=args.fp8_mode)
            if cv is not None:
                cv_mode = COST_VOLUME_PRECISIONS[precision]
                model.get_submodule(cv).cost_volume_quant = cv_mode
                model.get_submodule(cv).cost_volume_chunk = args.cv_chunk
                applied = f"{applied} + cost volume {COST_VOLUME_APPLIED[cv_mode]}"
        model.cuda()

        t0 = time.perf_counter()
        per_scene, _ = ev.evaluate(
            model,
            _batches(ev, args, root, hydra_exp),
            args.warmup,
            splat_dir=out,
            cvvdp_display=args.cvvdp_display,
        )
        metrics_path.write_text(json.dumps({
            "model": args.model,
            "experiment": hydra_exp,
            "precision": precision,
            "applied_precision": applied,
            "linears_quantized": len(fqns),
            "cost_volume_quant": model.get_submodule(cv).cost_volume_quant if cv else None,
            "gpu": torch.cuda.get_device_name(),
            "seconds": time.perf_counter() - t0,
            "summary": ev.summarize(per_scene),
            "per_scene": per_scene,
        }, indent=2))
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[done] {args.model} {precision}: {len(per_scene)} scenes", flush=True)


if __name__ == "__main__":
    main()
