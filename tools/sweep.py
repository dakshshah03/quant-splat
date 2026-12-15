"""Quantize one part of a model at a time, at fp16 / fp8 / int8, and measure each run.

For one model, the sweep runs the FP32 baseline once, then one run per
(target, precision). In each run only the target is quantized and everything
else stays FP32. Targets are:

* module targets: modules found by ``discover_targets`` (or named with
  ``--targets``). Every ``nn.Linear`` under the module gets the precision.
* ``cost_volume``: the model's cost-volume correlation (MVSplat, DepthSplat),
  through its ``cost_volume_quant`` attribute, computed ``--cv-chunk`` depth
  candidates at a time (default 16, as the quantized path always has).
* ``cost_volume_unchunked``: the same, with all depth candidates at once.
* ``fp32_repeat``: the unmodified model again, compared with the cached FP32
  run. Anything short of identical output is run-to-run nondeterminism, which
  bounds how small a quantization effect can be told apart from noise. With
  ``--deterministic`` PyTorch's deterministic algorithms are on for the whole
  run (use a fresh ``--out-dir`` so the baseline is deterministic too).

  Both cost-volume targets also run at ``fp32`` through the same code, so a
  precision's effect is its row minus that target's fp32 row, and chunking's
  effect is ``cost_volume__fp32`` minus ``cost_volume_unchunked__fp32``. The
  int8 / fp8 cost volume rounds the features through int8 / fp8, but the warp
  runs in fp16 (grid_sample has no int8 / fp8 kernel); ``applied_precision``
  says so.
* ``all_linear``: every module target at once; ``all``: that plus the cost volume.

Each run records PSNR / LPIPS / JOD against ground truth and against the FP32
renders, encode / render wall time, peak VRAM, and the target's weight bytes vs.
peak activation memory (``src/memory.py``). Results go to
``<out-dir>/<target>__<precision>.json`` and are combined into
``<out-dir>/summary.csv``. Finished runs are skipped on a rerun, so a job that
times out can be resubmitted.

fp8 is native on GPUs with FP8 tensor cores and simulated elsewhere (A100); the
JSON's ``applied_precision`` says which (``fp8`` or ``fp8_sim``). Simulated fp8
gives real accuracy numbers but not real VRAM or wall time.

Usage (from the repository root):

    uv run python tools/sweep.py --model depthsplat --experiment re10k \\
      --weights src/models/depthsplat/pretrained/<ckpt>.pth \\
      --max-scenes 20 --out-dir outputs/sweeps/depthsplat

    # list the targets first; pick a finer split with --target-depth
    uv run python tools/sweep.py --model mvsplat --experiment re10k \\
      --weights src/models/mvsplat/checkpoints/re10k.ckpt --list-targets
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch
from torch import nn

COST_VOLUME = "cost_volume"
COST_VOLUME_UNCHUNKED = "cost_volume_unchunked"
FP32_REPEAT = "fp32_repeat"
CV_TARGETS = (COST_VOLUME, COST_VOLUME_UNCHUNKED)
ALL_LINEAR = "all_linear"
ALL = "all"
COST_VOLUME_PRECISIONS = {"fp32": "fp32", "fp16": "fp16", "fp8": "fp8", "int8": "int8"}
# What each cost-volume mode actually computes in (see the module docstring).
COST_VOLUME_APPLIED = {"fp32": "fp32", "fp16": "fp16", "int8": "int8 (fp16 warp)", "fp8": "fp8_sim (fp16 warp)"}

# Default depth (levels below the model root) at which modules become targets.
DEFAULT_TARGET_DEPTH = {"mvsplat": 3, "depthsplat": 3, "anysplat": 3}

# Named targets that cover several modules, per model.
TARGET_GROUPS: dict[str, dict[str, list[str]]] = {
    "resplat": {
        # The recurrent refinement network (ReSplat's 14M "recurrent model").
        "recurrent": [
            "encoder.update_rgb_error_proj",
            "encoder.update_error_attn",
            "encoder.update_module",
            "encoder.update_head",
        ],
        # Heads of the initial Gaussian prediction.
        "init_heads": ["encoder.proj", "encoder.gaussian_head"],
    },
}
# Module targets used instead of depth-based discovery when --target-depth is not given.
DEFAULT_TARGETS: dict[str, list[str]] = {
    "resplat": [
        "encoder.depth_predictor.pretrained",   # DINOv2 ViT-B (monocular features)
        "encoder.depth_predictor.transformer",  # multi-view transformer
        "encoder.pt.blocks",                    # point transformer (initial Gaussians)
        "encoder.pt.mv_blocks",
        "init_heads",
        "recurrent",
        "encoder.update_error_attn",            # parts of the recurrent model
        "encoder.update_module",
        "encoder.update_head",
    ],
}


def group_members(model_name: str, target: str) -> list[str] | None:
    return TARGET_GROUPS.get(model_name, {}).get(target)


# --------------------------------------------------------------------------- targets


def _has_linear(module: nn.Module) -> bool:
    return any(isinstance(m, nn.Linear) for m in module.modules())


def discover_targets(model: nn.Module, depth: int, root: str = "encoder") -> list[str]:
    """Modules under ``root`` that hold at least one ``nn.Linear``, split down to ``depth``.

    Starting at ``root``, a module that holds Linears is split into its children
    until ``depth`` levels below the model root. A module is kept whole when it
    is at ``depth``, or when splitting it would leave out Linears that are its
    own (not inside any child). The result covers every Linear under ``root``
    exactly once.
    """
    start = model.get_submodule(root) if root else model
    targets: list[str] = []

    def walk(module: nn.Module, fqn: str, level: int) -> None:
        if not _has_linear(module):
            return
        children = [(name, child) for name, child in module.named_children()]
        own_linear = isinstance(module, nn.Linear)
        if level >= depth or own_linear or not children:
            targets.append(fqn)
            return
        for name, child in children:
            walk(child, f"{fqn}.{name}" if fqn else name, level + 1)

    walk(start, root, len(root.split(".")) if root else 0)
    return targets


def cost_volume_module(model: nn.Module) -> str | None:
    """FQN of the module with a ``cost_volume_quant`` switch, if the model has one."""
    for fqn, module in model.named_modules():
        if hasattr(module, "cost_volume_quant"):
            return fqn
    return None


def expand_target(
    model: nn.Module, target: str, module_targets: list[str], groups: dict[str, list[str]] | None = None
) -> tuple[list[str], bool]:
    """``(linear FQNs, quantize cost volume?)`` for one target name.

    ``groups`` maps named targets to the modules they cover (see TARGET_GROUPS).
    """
    from precision import linear_fqns

    groups = groups or {}

    def fqns_of(t: str) -> list[str]:
        return [f for m in groups.get(t, [t]) for f in linear_fqns(model, m)]

    if target in CV_TARGETS:
        return [], True
    if target == FP32_REPEAT:
        return [], False
    if target in (ALL, ALL_LINEAR):
        fqns = list(dict.fromkeys(f for t in module_targets for f in fqns_of(t)))
        return fqns, target == ALL and cost_volume_module(model) is not None
    return fqns_of(target), False


# --------------------------------------------------------------------------- runs


def _batches(ev, args, root: Path, hydra_exp: str):
    ns = argparse.Namespace(
        data_dir=args.data_dir,
        llffhold=args.llffhold,
        max_views=args.max_views,
        max_scenes=args.max_scenes,
    )
    return ev._batches_for_run(ns, root, hydra_exp)


def _first_batch(ev, args, root, hydra_exp):
    return next(iter(_batches(ev, args, root, hydra_exp)))[1]


def _compare(fp32_preds, quant_preds, cvvdp_display: str) -> list[dict]:
    from metrics import compute_jod
    from src.evaluation.metrics import compute_lpips, compute_psnr

    rows = []
    for (scene, ref_cpu), (q_scene, q_cpu) in zip(fp32_preds, quant_preds, strict=True):
        if scene != q_scene:
            raise RuntimeError(f"scene order changed: {scene!r} vs {q_scene!r}")
        ref, q = ref_cpu.cuda(), q_cpu.cuda()
        jod = compute_jod(ref, q, display_name=cvvdp_display).mean().item()
        rows.append(
            {
                "scene": scene,
                "jod": jod,
                "max_abs_diff": (ref.float() - q.float()).abs().max().item(),
                "jod_loss": max(0.0, 10.0 - jod),
                "psnr": compute_psnr(ref, q).mean().item(),
                "lpips": compute_lpips(ref, q).mean().item(),
            }
        )
        del ref, q
    return rows


def _mean(rows: list[dict], key: str) -> float:
    return sum(r[key] for r in rows) / len(rows)


def run_baseline(ev, args, root, hydra_exp, targets, out_dir: Path):
    from harness import load_model
    from memory import weights_vs_activations

    json_path, preds_path = out_dir / "fp32.json", out_dir / "fp32_preds.pt"
    if json_path.is_file() and preds_path.is_file():
        print(f"[fp32] reusing {json_path}")
        return json.loads(json_path.read_text()), torch.load(preds_path)

    if args.deterministic:
        torch.manual_seed(0)  # same RNG state for the baseline and every run
    model = load_model(args.model, args.weights, args.experiment).cuda().eval()
    preds: list = []
    per_scene, stage_memory = ev.evaluate(
        model,
        _batches(ev, args, root, hydra_exp),
        args.warmup,
        breakdown=True,
        cvvdp_display=args.cvvdp_display,
        preds_out=preds,
    )
    batch = _first_batch(ev, args, root, hydra_exp)
    encoder_children = [f"encoder.{n}" for n, _ in model.encoder.named_children()]
    cv = cost_volume_module(model)
    memory = weights_vs_activations(
        model,
        list(dict.fromkeys([
            *encoder_children,
            *(m for t in targets for m in TARGET_GROUPS.get(args.model, {}).get(t, [t])),
            *([cv] if cv else []),
        ])),
        lambda: ev.run_scene(model, batch),
    )
    result = {
        "model": args.model,
        "experiment": hydra_exp,
        "target": None,
        "precision": "fp32",
        "applied_precision": "fp32",
        "gpu": torch.cuda.get_device_name(),
        "scenes": len(per_scene),
        "summary": ev.summarize(per_scene),
        "memory_breakdown": stage_memory,
        "module_memory": memory,
        "per_scene": per_scene,
    }
    json_path.write_text(json.dumps(result, indent=2))
    torch.save(preds, preds_path)
    del model, batch
    gc.collect()
    torch.cuda.empty_cache()
    return result, preds


def run_one(ev, args, root, hydra_exp, target, precision, module_targets, fp32_preds) -> dict:
    from harness import load_model
    from memory import weights_vs_activations
    from precision import apply_precision

    if args.deterministic:
        torch.manual_seed(0)
    model = load_model(args.model, args.weights, args.experiment).eval()
    groups = TARGET_GROUPS.get(args.model, {})
    fqns, with_cv = expand_target(model, target, module_targets, groups)
    applied = None
    if fqns:
        model.cuda()
        applied = apply_precision(model, fqns, precision, fp8_mode=args.fp8_mode)
    model.cuda()
    cv = cost_volume_module(model)
    if target == FP32_REPEAT:
        applied = "fp32"
    cv_chunk = None
    if with_cv:
        cv_mode = COST_VOLUME_PRECISIONS[precision]
        cv_chunk = 0 if target == COST_VOLUME_UNCHUNKED else args.cv_chunk
        cv_module = model.get_submodule(cv)
        cv_module.cost_volume_quant = cv_mode
        cv_module.cost_volume_chunk = cv_chunk
        applied = applied or COST_VOLUME_APPLIED[cv_mode]

    preds: list = []
    t0 = time.perf_counter()
    per_scene, _ = ev.evaluate(
        model,
        _batches(ev, args, root, hydra_exp),
        args.warmup,
        cvvdp_display=args.cvvdp_display,
        preds_out=preds,
    )
    vs_fp32 = _compare(fp32_preds, preds, args.cvvdp_display)

    batch = _first_batch(ev, args, root, hydra_exp)
    mem_targets = [
        m
        for t in (module_targets if target in (ALL, ALL_LINEAR) else [target])
        if t not in (*CV_TARGETS, FP32_REPEAT)
        for m in groups.get(t, [t])
    ]
    mem_targets = list(dict.fromkeys(mem_targets))
    if with_cv and cv:
        mem_targets.append(cv)
    memory = weights_vs_activations(model, mem_targets, lambda: ev.run_scene(model, batch))
    result = {
        "model": args.model,
        "experiment": hydra_exp,
        "target": target,
        "precision": precision,
        "applied_precision": applied,
        "linears_quantized": len(fqns),
        "cost_volume_quant": model.get_submodule(cv).cost_volume_quant if cv else None,
        "cost_volume_chunk": cv_chunk,  # depth candidates per chunk; 0 = all at once
        "gpu": torch.cuda.get_device_name(),
        "scenes": len(per_scene),
        "seconds": time.perf_counter() - t0,
        "summary": ev.summarize(per_scene),
        "quant_vs_fp32": {
            **{k: _mean(vs_fp32, k) for k in ("jod", "jod_loss", "psnr", "lpips")},
            "max_abs_diff": max(r["max_abs_diff"] for r in vs_fp32),
            "identical_scenes": sum(r["max_abs_diff"] == 0.0 for r in vs_fp32),
        },
        "deterministic": args.deterministic,
        "module_memory": memory,
        "per_scene": per_scene,
        "per_scene_vs_fp32": vs_fp32,
    }
    del model, batch
    gc.collect()
    torch.cuda.empty_cache()
    return result


# --------------------------------------------------------------------------- summary


SUMMARY_FIELDS = [
    "model", "target", "precision", "applied_precision", "cv_chunk", "linears_quantized",
    "psnr", "lpips", "jod", "d_psnr", "d_lpips", "d_jod",
    "jod_vs_fp32", "psnr_vs_fp32", "lpips_vs_fp32", "max_abs_diff_vs_fp32",
    "psnr_steps",
    "encode_ms", "render_ms", "peak_vram_mb", "d_peak_vram_mb",
    "target_weights_mib", "target_weights_mib_fp32",
    "target_activation_peak_mib", "target_activation_peak_mib_fp32", "error",
]


def write_summary(out_dir: Path) -> Path:
    base_path = out_dir / "fp32.json"
    base = json.loads(base_path.read_text()) if base_path.is_file() else None
    base_mem = base.get("module_memory", {}) if base else {}
    rows = []
    for path in sorted(out_dir.glob("*__*.json")):
        r = json.loads(path.read_text())
        row = {k: r.get(k) for k in ("model", "target", "precision", "applied_precision", "linears_quantized")}
        row["cv_chunk"] = r.get("cost_volume_chunk") if r.get("cost_volume_quant") else ""
        if "error" in r:
            row["error"] = r["error"].splitlines()[-1] if r["error"] else "error"
            rows.append(row)
            continue
        s = r["summary"]
        row.update({k: s[k] for k in ("psnr", "lpips", "jod", "encode_ms", "render_ms", "peak_vram_mb")})
        if "psnr_steps" in s:  # ReSplat: PSNR after 0..num_refine refinement steps
            row["psnr_steps"] = " ".join(f"{v:.3f}" for v in s["psnr_steps"])
        if base:
            b = base["summary"]
            for k in ("psnr", "lpips", "jod", "peak_vram_mb"):
                row[f"d_{k}"] = s[k] - b[k]
        q = r["quant_vs_fp32"]
        row.update(jod_vs_fp32=q["jod"], psnr_vs_fp32=q["psnr"], lpips_vs_fp32=q["lpips"],
                   max_abs_diff_vs_fp32=q.get("max_abs_diff"))
        mem = r.get("module_memory", {})
        row["target_weights_mib"] = sum(v["weights_mib"] for v in mem.values())
        row["target_activation_peak_mib"] = max((v["activation_peak_mib"] for v in mem.values()), default=0.0)
        if all(k in base_mem for k in mem):
            row["target_weights_mib_fp32"] = sum(base_mem[k]["weights_mib"] for k in mem)
            row["target_activation_peak_mib_fp32"] = max(
                (base_mem[k]["activation_peak_mib"] for k in mem), default=0.0
            )
        rows.append(row)
    if base:
        b = base["summary"]
        base_row = {"model": base["model"], "target": "-", "precision": "fp32", "applied_precision": "fp32",
                    **{k: b[k] for k in ("psnr", "lpips", "jod", "encode_ms", "render_ms", "peak_vram_mb")}}
        if "psnr_steps" in b:
            base_row["psnr_steps"] = " ".join(f"{v:.3f}" for v in b["psnr_steps"])
        rows.insert(0, base_row)
    path = out_dir / "summary.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


# --------------------------------------------------------------------------- main


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True, help="mvsplat, depthsplat, anysplat, or resplat")
    p.add_argument("--experiment", required=True, help="Hydra experiment, e.g. re10k or dl3dv")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--precisions", nargs="+", default=["fp16", "fp8", "int8"],
                   choices=["fp16", "fp8", "int8"])
    p.add_argument("--targets", nargs="+",
                   help="module FQNs and/or cost_volume, cost_volume_unchunked, all_linear, all, "
                        "fp32_repeat (default: discovered)")
    p.add_argument("--deterministic", action="store_true",
                   help="use PyTorch deterministic algorithms and no TF32 for the whole run")
    p.add_argument("--cv-chunk", type=int, default=16,
                   help="depth candidates per chunk for the cost_volume and all targets (default 16)")
    p.add_argument("--target-depth", type=int,
                   help="levels below the model root at which modules become targets "
                        "(default 3; 4+ gives per-layer targets)")
    p.add_argument("--list-targets", action="store_true", help="print the targets and exit")
    p.add_argument("--fp8-mode", default="auto", choices=["auto", "native", "sim"])
    p.add_argument("--max-scenes", type=int, default=20)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--cvvdp-display", default=None)
    p.add_argument("--retry-errors", action="store_true", help="rerun targets whose last run failed")
    p.add_argument("--data-dir", type=Path, help="AnySplat image folders (see evaluate.py)")
    p.add_argument("--llffhold", type=int, default=4)
    p.add_argument("--max-views", type=int)
    args = p.parse_args(argv)
    args.model = args.model.strip().lower()
    # test_batches chdirs into the checkout, so make every path absolute first.
    args.weights = args.weights.resolve()
    args.out_dir = args.out_dir.resolve()
    if args.data_dir is not None:
        args.data_dir = args.data_dir.resolve()
    if args.target_depth is None and args.model not in DEFAULT_TARGETS:
        args.target_depth = DEFAULT_TARGET_DEPTH.get(args.model, 3)
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.deterministic:
        # cuBLAS reads this when it first initializes, which has not happened yet.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(0)
    else:
        torch.set_float32_matmul_precision("high")

    # Import our own modules before any model code runs: a failed `import cv2` leaves
    # OpenCV's package directory on sys.path, and its config.py would shadow ours.
    import evaluate as ev
    from harness import find_checkout, load_model
    from harness.feedforward import resolve_hydra_experiment
    from metrics import DEFAULT_CVVDP_DISPLAY

    # Targets come from the module tree, which the CPU model already has.
    cpu_model = load_model(args.model, args.weights, args.experiment)
    groups = TARGET_GROUPS.get(args.model, {})
    if args.target_depth is None:
        module_targets = list(DEFAULT_TARGETS[args.model])
    else:
        module_targets = discover_targets(cpu_model, args.target_depth)
    for t in module_targets:
        for m in groups.get(t, [t]):
            cpu_model.get_submodule(m)  # raises on a bad FQN
    cv = cost_volume_module(cpu_model)
    if args.targets:
        unknown = [t for t in args.targets if t not in (*CV_TARGETS, ALL, ALL_LINEAR, FP32_REPEAT)]
        for t in unknown:
            for m in groups.get(t, [t]):
                cpu_model.get_submodule(m)  # raises on a bad FQN
        targets = list(args.targets)
        module_targets = unknown or module_targets
    else:
        targets = [FP32_REPEAT, *module_targets, *(CV_TARGETS if cv else ()), ALL_LINEAR, *([ALL] if cv else [])]
    if any(t in CV_TARGETS for t in targets) and cv is None:
        raise SystemExit(f"{args.model} has no cost volume")

    print(f"{args.model}: {len(targets)} targets x {len(args.precisions)} precisions")
    for t in targets:
        n = len(expand_target(cpu_model, t, module_targets, groups)[0])
        print(f"  {t:60s} {n:5d} Linear{'' if n == 1 else 's'}" + ("  + cost volume" if t in (*CV_TARGETS, ALL) and cv else ""))
    if args.list_targets:
        return
    del cpu_model
    gc.collect()

    args.cvvdp_display = args.cvvdp_display or DEFAULT_CVVDP_DISPLAY
    root = find_checkout(args.model)
    if root is None:
        raise SystemExit(f"no checkout under src/models for {args.model!r}")
    hydra_exp = resolve_hydra_experiment(root, args.experiment)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "targets.json").write_text(json.dumps(
        {"targets": targets, "module_targets": module_targets, "cost_volume_module": cv,
         "target_depth": args.target_depth}, indent=2))

    _, fp32_preds = run_baseline(ev, args, root, hydra_exp, module_targets, args.out_dir)

    for target in targets:
        # Cost-volume targets also run at fp32 through the same code path.
        precisions = (["fp32"] if target in CV_TARGETS else []) + list(args.precisions)
        if target == FP32_REPEAT:
            precisions = ["fp32"]
        for precision in precisions:
            path = args.out_dir / f"{target}__{precision}.json"
            if path.is_file():
                prior = json.loads(path.read_text())
                if "error" not in prior or not args.retry_errors:
                    print(f"[skip] {path.name}")
                    continue
            print(f"[run] {target} @ {precision}")
            try:
                result = run_one(ev, args, root, hydra_exp, target, precision, module_targets, fp32_preds)
            except Exception:  # keep sweeping; the error is recorded for this run
                traceback.print_exc()
                result = {"model": args.model, "target": target, "precision": precision,
                          "error": traceback.format_exc()}
                gc.collect()
                torch.cuda.empty_cache()
            path.write_text(json.dumps(result, indent=2))
            write_summary(args.out_dir)
    print(f"wrote {write_summary(args.out_dir)}")


if __name__ == "__main__":
    main()
