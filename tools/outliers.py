"""Find massive activations and channel-wise outliers in an unquantized model.

Hooks the input of every ``nn.Linear`` (and, with ``--include-conv``, every
``nn.Conv2d``) of the FP32 model, runs test scenes, and checks each activation
matrix ``A`` (tokens x channels) against two definitions:

Massive activation: an element ``A_ij`` with
    |A_ij| > eta_m * mean(|A|)   and   |A_ij| > gamma        (eta_m=300, gamma=50)

Channel-wise outlier: a channel ``i`` with
    |mean(A_i)| > eta_c * std(A) + mean(|A|)   and   std(A_i) < beta   (eta_c=3, beta=0.6)

``A_i`` is column ``i`` (one channel over all tokens). Both tests use magnitudes
so that large negative activations count too; pass ``--signed`` to use the
signed values exactly as written (``A_ij > ...``, ``mean(A_i) > ...``).

A Linear input ``[..., C]`` becomes ``[tokens, C]``; a Conv2d input
``[N, C, H, W]`` becomes ``[N*H*W, C]``. Every call of a module is one matrix,
so a module that runs once per view is checked per view.

Outputs in ``--out-dir``:
  outliers.json      per-layer counts, worst ratios, top massive elements, outlier channels
  outliers.csv       one row per layer, sorted by massive count then outlier channels
  3d/<layer>.png     |A| surfaces (tokens x channels) for the worst layers, like the
                     plots in the massive-activations literature

Usage (from repository root):

    uv run python tools/outliers.py --model depthsplat --experiment re10k \\
      --weights src/models/depthsplat/pretrained/<ckpt>.pth \\
      --num-scenes 10 --out-dir outputs/outliers/depthsplat
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch
from torch import nn


@dataclass(frozen=True)
class Thresholds:
    massive_eta: float = 300.0
    massive_gamma: float = 50.0
    channel_eta: float = 3.0
    channel_beta: float = 0.6
    signed: bool = False


def as_matrix(x: torch.Tensor, conv: bool) -> torch.Tensor:
    """``[tokens, channels]`` view of a Linear (``[..., C]``) or Conv2d (``[N, C, H, W]``) input."""
    if conv:
        return x.movedim(1, -1).reshape(-1, x.shape[1])
    return x.reshape(-1, x.shape[-1])


def detect(a: torch.Tensor, th: Thresholds) -> dict:
    """Apply both definitions to one ``[tokens, channels]`` matrix."""
    a = a.float()
    mag = a.abs()
    mean_abs = mag.mean()
    vals = a if th.signed else mag
    massive = (vals > th.massive_eta * mean_abs) & (vals > th.massive_gamma)

    std_all = a.std() if a.numel() > 1 else a.new_zeros(())
    chan_mean = a.mean(0)
    chan_std = a.std(0) if a.shape[0] > 1 else torch.zeros_like(chan_mean)
    chan_vals = chan_mean if th.signed else chan_mean.abs()
    channel = (chan_vals > th.channel_eta * std_all + mean_abs) & (chan_std < th.channel_beta)

    absmax = mag.max()
    return {
        "massive_mask": massive,
        "channel_mask": channel,
        "mean_abs": mean_abs.item(),
        "std": std_all.item(),
        "absmax": absmax.item(),
        "max_ratio": (absmax / mean_abs.clamp(min=1e-12)).item(),
    }


@dataclass
class LayerStats:
    kind: str
    calls: int = 0
    tokens: int = 0
    channels: int = 0
    massive_count: int = 0
    calls_with_massive: int = 0
    massive_channel_hits: dict[int, int] = field(default_factory=dict)  # channel -> # massive elements
    outlier_channel_calls: dict[int, int] = field(default_factory=dict)  # channel -> # calls flagged
    top_massive: list[tuple[float, int, int, int]] = field(default_factory=list)  # (value, call, token, chan)
    absmax: float = 0.0
    max_ratio: float = 0.0
    mean_abs_sum: float = 0.0

    def update(self, a: torch.Tensor, th: Thresholds, top_k: int) -> None:
        r = detect(a, th)
        call = self.calls
        self.calls += 1
        self.tokens += a.shape[0]
        self.channels = a.shape[1]
        self.absmax = max(self.absmax, r["absmax"])
        self.max_ratio = max(self.max_ratio, r["max_ratio"])
        self.mean_abs_sum += r["mean_abs"]

        mask = r["massive_mask"]
        n = int(mask.sum())
        if n:
            self.massive_count += n
            self.calls_with_massive += 1
            idx = mask.nonzero()
            for ch, cnt in zip(*torch.unique(idx[:, 1], return_counts=True)):
                self.massive_channel_hits[int(ch)] = self.massive_channel_hits.get(int(ch), 0) + int(cnt)
            values = a[mask].float()
            order = values.abs().argsort(descending=True)[:top_k]
            for i in order.tolist():
                self.top_massive.append((float(values[i]), call, int(idx[i, 0]), int(idx[i, 1])))
            self.top_massive.sort(key=lambda t: -abs(t[0]))
            del self.top_massive[top_k:]
        for ch in r["channel_mask"].nonzero().flatten().tolist():
            self.outlier_channel_calls[ch] = self.outlier_channel_calls.get(ch, 0) + 1

    def summary(self, min_call_fraction: float) -> dict:
        persistent = sorted(
            (c for c, k in self.outlier_channel_calls.items() if k >= min_call_fraction * self.calls),
            key=lambda c: -self.outlier_channel_calls[c],
        )
        return {
            "kind": self.kind,
            "calls": self.calls,
            "tokens_per_call": self.tokens / max(self.calls, 1),
            "channels": self.channels,
            "mean_abs": self.mean_abs_sum / max(self.calls, 1),
            "absmax": self.absmax,
            "max_ratio": self.max_ratio,
            "massive_count": self.massive_count,
            "calls_with_massive": self.calls_with_massive,
            "massive_channels": dict(sorted(self.massive_channel_hits.items(), key=lambda kv: -kv[1])),
            "top_massive": [
                {"value": v, "call": c, "token": t, "channel": ch} for v, c, t, ch in self.top_massive
            ],
            "outlier_channels": persistent,
            "outlier_channel_calls": {c: self.outlier_channel_calls[c] for c in persistent},
            "outlier_channels_any_call": len(self.outlier_channel_calls),
        }


class OutlierScanner:
    def __init__(
        self,
        model: nn.Module,
        th: Thresholds,
        include_conv: bool,
        top_k: int = 10,
        sample_tokens: int = 4096,
    ):
        self.model, self.th, self.top_k, self.sample_tokens = model, th, top_k, sample_tokens
        self.stats: dict[str, LayerStats] = {}
        self.samples: dict[str, torch.Tensor] = {}  # first call's |A| on CPU, for plots
        self.keep_samples = True
        self._handles = []
        kinds = (nn.Linear, nn.Conv2d) if include_conv else (nn.Linear,)
        for fqn, module in model.named_modules():
            if isinstance(module, kinds):
                self._handles.append(module.register_forward_pre_hook(self._hook(fqn, module)))

    def _hook(self, fqn: str, module: nn.Module):
        conv = isinstance(module, nn.Conv2d)

        def hook(_module, args):
            x = args[0]
            if not torch.is_tensor(x) or x.numel() == 0:
                return
            a = as_matrix(x.detach(), conv)
            stats = self.stats.setdefault(fqn, LayerStats(kind="conv2d" if conv else "linear"))
            stats.update(a, self.th, self.top_k)
            if self.keep_samples and fqn not in self.samples:
                # Cap the tokens kept per layer so host memory stays small.
                self.samples[fqn] = a[: self.sample_tokens].abs().float().cpu()

        return hook

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


# --------------------------------------------------------------------------- plots


def plot_surface(a: torch.Tensor, title: str, path: Path, max_tokens: int = 160, max_channels: int = 200) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    a = a.numpy()
    # Max-pool down to the grid matplotlib draws, so single spikes stay visible
    # (matplotlib's own rcount/ccount striding would skip them).
    t_step = -(-a.shape[0] // max_tokens)
    c_step = -(-a.shape[1] // max_channels)
    t = -(-a.shape[0] // t_step) * t_step
    c = -(-a.shape[1] // c_step) * c_step
    a = np.pad(a, ((0, t - a.shape[0]), (0, c - a.shape[1])))
    a = a.reshape(t // t_step, t_step, c // c_step, c_step).max(axis=(1, 3))
    tokens, channels = np.meshgrid(np.arange(a.shape[0]) * t_step, np.arange(a.shape[1]) * c_step, indexing="ij")

    fig = plt.figure(figsize=(7, 5.5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(channels, tokens, a, cmap="viridis", linewidth=0, antialiased=False,
                    rcount=a.shape[0], ccount=a.shape[1])
    ax.set_xlabel("channel")
    ax.set_ylabel("token")
    ax.set_zlabel("|activation|")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _slug(fqn: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", fqn)


# --------------------------------------------------------------------------- main


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--experiment", required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--num-scenes", type=int, default=10)
    p.add_argument("--include-conv", action="store_true")
    p.add_argument("--massive-eta", type=float, default=300.0)
    p.add_argument("--massive-gamma", type=float, default=50.0)
    p.add_argument("--channel-eta", type=float, default=3.0)
    p.add_argument("--channel-beta", type=float, default=0.6)
    p.add_argument("--signed", action="store_true", help="use signed values, exactly as the definitions are written")
    p.add_argument("--min-call-fraction", type=float, default=0.5,
                   help="report a channel as an outlier if flagged in at least this fraction of calls")
    p.add_argument("--plot-top", type=int, default=12, help="3D plots for this many worst layers")
    p.add_argument("--data-dir", type=Path, help="AnySplat image folders (see evaluate.py)")
    p.add_argument("--llffhold", type=int, default=4)
    p.add_argument("--max-views", type=int)
    args = p.parse_args(argv)
    args.model = args.model.strip().lower()
    args.weights = args.weights.resolve()
    args.out_dir = args.out_dir.resolve()
    if args.data_dir is not None:
        args.data_dir = args.data_dir.resolve()
    return args


@torch.no_grad()
def main(argv=None) -> None:
    args = parse_args(argv)
    torch.set_float32_matmul_precision("high")

    import evaluate as ev
    from harness import find_checkout, load_model
    from harness.feedforward import resolve_hydra_experiment

    root = find_checkout(args.model)
    if root is None:
        raise SystemExit(f"no checkout under src/models for {args.model!r}")
    hydra_exp = resolve_hydra_experiment(root, args.experiment)
    model = load_model(args.model, args.weights, args.experiment).cuda().eval()
    th = Thresholds(args.massive_eta, args.massive_gamma, args.channel_eta, args.channel_beta, args.signed)

    batches = ev._batches_for_run(
        argparse.Namespace(data_dir=args.data_dir, llffhold=args.llffhold,
                           max_views=args.max_views, max_scenes=args.num_scenes),
        root, hydra_exp,
    )
    scanner = OutlierScanner(model, th, args.include_conv)
    scenes = []
    try:
        for i, (scene, batch) in enumerate(batches):
            ev.run_scene(model, batch)
            scanner.keep_samples = False
            scenes.append(scene)
            print(f"[{i + 1}] {scene}  layers seen: {len(scanner.stats)}")
    finally:
        scanner.remove()
    if not scenes:
        raise SystemExit("no test scenes were loaded")

    layers = {fqn: s.summary(args.min_call_fraction) for fqn, s in scanner.stats.items()}
    ranked = sorted(
        layers,
        key=lambda f: (layers[f]["massive_count"], len(layers[f]["outlier_channels"]), layers[f]["max_ratio"]),
        reverse=True,
    )
    totals = {
        "layers": len(layers),
        "layers_with_massive": sum(1 for v in layers.values() if v["massive_count"]),
        "layers_with_outlier_channels": sum(1 for v in layers.values() if v["outlier_channels"]),
        "massive_elements": sum(v["massive_count"] for v in layers.values()),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "outliers.json").write_text(json.dumps({
        "model": args.model, "experiment": hydra_exp, "weights": str(args.weights),
        "scenes": scenes, "thresholds": th.__dict__, "min_call_fraction": args.min_call_fraction,
        "totals": totals, "layers": {f: layers[f] for f in ranked},
    }, indent=2))

    with (args.out_dir / "outliers.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "kind", "channels", "calls", "massive_count", "calls_with_massive",
                    "top_massive_channels", "max_abs", "max_ratio", "mean_abs",
                    "outlier_channels", "outlier_channel_ids"])
        for fqn in ranked:
            v = layers[fqn]
            w.writerow([fqn, v["kind"], v["channels"], v["calls"], v["massive_count"], v["calls_with_massive"],
                        " ".join(map(str, list(v["massive_channels"])[:8])), f"{v['absmax']:.2f}",
                        f"{v['max_ratio']:.1f}", f"{v['mean_abs']:.4f}", len(v["outlier_channels"]),
                        " ".join(map(str, v["outlier_channels"][:16]))])

    for fqn in ranked[: args.plot_top]:
        if fqn in scanner.samples:
            v = layers[fqn]
            plot_surface(
                scanner.samples[fqn],
                f"{args.model} {fqn}\nmassive={v['massive_count']}  outlier ch={len(v['outlier_channels'])}  "
                f"max/mean={v['max_ratio']:.0f}",
                args.out_dir / "3d" / f"{_slug(fqn)}.png",
            )
    print(json.dumps(totals, indent=2))
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
