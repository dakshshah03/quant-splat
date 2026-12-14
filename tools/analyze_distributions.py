"""Verify quantization at inference and plot weight/activation/cost-volume distributions.

Measures per-layer and per-channel/embedding-dimension statistics of:
  1. Model weights (nn.Linear, optionally nn.Conv2d)
  2. Layer input activations (across test scenes)
  3. Cost-volume input features, raw cost volume (by depth candidate D), and
     refined cost-volume logits (for DepthSplat and MVSplat)

When --config is passed, also runs a quantization verification check comparing
the FP32 model against the TorchAO / cost-volume quantized model on the first
scene to confirm quantized tensors and paths are actively used at inference.

Usage (from repository root):

    uv run python tools/analyze_distributions.py \
      --weights src/models/depthsplat/pretrained/<ckpt>.pth \
      --config configs/depthsplat.yaml \
      --num-scenes 5 \
      --out-dir outputs/distributions/depthsplat

    uv run python tools/analyze_distributions.py \
      --weights src/models/mvsplat/checkpoints/re10k.ckpt \
      --model mvsplat --experiment re10k \
      --num-scenes 5 \
      --out-dir outputs/distributions/mvsplat

Cost volumes also get the signed INT8 quantize->dequantize error (dequant - orig), averaged
along every axis (view, depth candidate, H, W, scene), by value and by position inside one
step: ``int8_bias`` in stats.json, ``07_cost_volume_quant_bias_<key>.png`` and
``cv_bias_<key>[_maps].npz``. ``--bias-only`` measures just that and skips the rest.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from config import ExperimentConfig, load_config
from evaluate import _UNSUPPORTED, run_scene, test_batches
from harness import find_checkout, load_model
from harness.feedforward import resolve_hydra_experiment
from quantize import quantize_model


# ---------------------------------------------------------------------------
# Streaming tensor statistics (kept light on GPU/CPU memory)
# ---------------------------------------------------------------------------


def _sqnr_db(x: torch.Tensor, x_q: torch.Tensor) -> float:
    signal = (x.double() ** 2).sum().item()
    noise = ((x.double() - x_q.double()) ** 2).sum().item()
    if signal == 0.0:
        return float("inf")
    if noise == 0.0:
        return 120.0
    return 10.0 * math.log10(signal / noise)


def _sim_int8_per_tensor(x: torch.Tensor) -> torch.Tensor:
    scale = x.abs().amax().clamp(min=1e-8) / 127.0
    return (x / scale).round().clamp(-127, 127) * scale


def _sim_int8_per_row(x_2d: torch.Tensor) -> torch.Tensor:
    scale = x_2d.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    return (x_2d / scale).round().clamp(-127, 127) * scale


def _safe_quantiles(flat: torch.Tensor, qs: tuple[float, ...], max_samples: int = 2_000_000) -> list[float]:
    n = flat.numel()
    if n == 0:
        return [0.0 for _ in qs]
    if n > max_samples:
        step = max(1, n // max_samples)
        flat = flat[::step]
    q_tensor = torch.tensor(qs, dtype=torch.float32, device=flat.device)
    return torch.quantile(flat.float(), q_tensor).cpu().tolist()


@dataclass
class StreamingChannelStats:
    """Running per-channel and global statistics across multiple forward calls."""

    num_channels: int
    count: int = 0  # total tokens / spatial positions per channel
    sum_c: np.ndarray = field(init=False)
    sum2_c: np.ndarray = field(init=False)
    min_c: np.ndarray = field(init=False)
    max_c: np.ndarray = field(init=False)
    absmax_c: np.ndarray = field(init=False)
    # Global moments for kurtosis
    g_count: int = 0
    g_sum: float = 0.0
    g_sum2: float = 0.0
    g_sum3: float = 0.0
    g_sum4: float = 0.0
    g_min: float = float("inf")
    g_max: float = float("-inf")
    # Running averages of per-call metrics
    calls: int = 0
    sqnr_per_tensor_sum: float = 0.0
    sqnr_per_row_sum: float = 0.0
    # Reservoir sample for quantiles and histograms (CPU float32)
    sample_cap: int = 200_000
    samples: list[np.ndarray] = field(default_factory=list)
    sample_len: int = 0

    def __post_init__(self) -> None:
        c = self.num_channels
        self.sum_c = np.zeros(c, dtype=np.float64)
        self.sum2_c = np.zeros(c, dtype=np.float64)
        self.min_c = np.full(c, np.inf, dtype=np.float64)
        self.max_c = np.full(c, -np.inf, dtype=np.float64)
        self.absmax_c = np.zeros(c, dtype=np.float64)

    def update(self, x_2d: torch.Tensor) -> None:
        """Update with a 2D tensor of shape [N, C]."""
        if x_2d.numel() == 0:
            return
        x = x_2d.detach().float()
        n, c = x.shape
        if c != self.num_channels:
            return

        self.count += n
        self.sum_c += x.sum(dim=0, dtype=torch.float64).cpu().numpy()
        self.sum2_c += (x.double() ** 2).sum(dim=0).cpu().numpy()
        self.min_c = np.minimum(self.min_c, x.amin(dim=0).cpu().numpy())
        self.max_c = np.maximum(self.max_c, x.amax(dim=0).cpu().numpy())
        self.absmax_c = np.maximum(self.absmax_c, x.abs().amax(dim=0).cpu().numpy())

        xd = x.double()
        self.g_count += x.numel()
        self.g_sum += xd.sum().item()
        self.g_sum2 += (xd ** 2).sum().item()
        self.g_sum3 += (xd ** 3).sum().item()
        self.g_sum4 += (xd ** 4).sum().item()
        self.g_min = min(self.g_min, x.min().item())
        self.g_max = max(self.g_max, x.max().item())

        self.calls += 1
        self.sqnr_per_tensor_sum += _sqnr_db(x, _sim_int8_per_tensor(x))
        self.sqnr_per_row_sum += _sqnr_db(x, _sim_int8_per_row(x))

        # Keep bounded random/strided sample for percentiles and histograms.
        remaining = self.sample_cap - self.sample_len
        if remaining > 0:
            flat = x.reshape(-1)
            take = min(remaining, 40_000, flat.numel())
            if flat.numel() > take:
                idx = torch.linspace(0, flat.numel() - 1, take, device=flat.device).long()
                sub = flat[idx].cpu().numpy()
            else:
                sub = flat.cpu().numpy()
            self.samples.append(sub)
            self.sample_len += len(sub)

    def finalize(self) -> dict[str, Any]:
        if self.count == 0 or self.g_count == 0:
            return {}
        mean_c = self.sum_c / self.count
        var_c = np.maximum(self.sum2_c / self.count - mean_c ** 2, 0.0)
        std_c = np.sqrt(var_c)

        mean = self.g_sum / self.g_count
        var = max(self.g_sum2 / self.g_count - mean ** 2, 1e-18)
        std = math.sqrt(var)
        # Central 4th moment for excess kurtosis
        m4 = (
            self.g_sum4 / self.g_count
            - 4.0 * mean * (self.g_sum3 / self.g_count)
            + 6.0 * (mean ** 2) * (self.g_sum2 / self.g_count)
            - 3.0 * (mean ** 4)
        )
        excess_kurtosis = m4 / (var ** 2) - 3.0

        absmax = max(abs(self.g_min), abs(self.g_max))
        sample_arr = np.concatenate(self.samples) if self.samples else np.zeros(1, dtype=np.float32)
        p01, p50, p99 = np.quantile(sample_arr, [0.01, 0.50, 0.99]).tolist()
        abs_sample = np.abs(sample_arr)
        abs_p99, abs_p999 = np.quantile(abs_sample, [0.99, 0.999]).tolist()

        hist_counts, hist_edges = np.histogram(sample_arr, bins=128)

        return {
            "num_channels": self.num_channels,
            "num_elements": self.g_count,
            "min": float(self.g_min),
            "max": float(self.g_max),
            "absmax": float(absmax),
            "mean": float(mean),
            "std": float(std),
            "p01": float(p01),
            "p50": float(p50),
            "p99": float(p99),
            "abs_p99": float(abs_p99),
            "abs_p999": float(abs_p999),
            "outlier_ratio_std": float(absmax / max(std, 1e-12)),
            "outlier_ratio_p999": float(absmax / max(abs_p999, 1e-12)),
            "excess_kurtosis": float(excess_kurtosis),
            "sqnr_int8_per_tensor_db": float(self.sqnr_per_tensor_sum / max(self.calls, 1)),
            "sqnr_int8_per_row_db": float(self.sqnr_per_row_sum / max(self.calls, 1)),
            "channel_mean": mean_c.tolist(),
            "channel_std": std_c.tolist(),
            "channel_min": self.min_c.tolist(),
            "channel_max": self.max_c.tolist(),
            "channel_absmax": self.absmax_c.tolist(),
            "channel_max_to_median_absmax": float(
                np.max(self.absmax_c) / max(float(np.median(self.absmax_c)), 1e-12)
            ),
            "hist_counts": hist_counts.tolist(),
            "hist_edges": hist_edges.tolist(),
        }


# Axis names of a [N, D, H, W] cost volume. N is (v b); evaluation uses b=1, so N is the view.
_CV_AXES = ("view", "depth", "H", "W")


class QuantBiasStats:
    """Signed INT8 quantize->dequantize error (x_q - x) of a [N, D, H, W] tensor, across scenes.

    The per-element sums keep every axis, so any axis or pair of axes can be averaged at the
    end. Error is also binned by value (x / step) and by position inside one step, to tell a
    rounding bias from a clipping bias.
    """

    VALUE_BINS = 64
    FRAC_BINS = 20

    def __init__(self) -> None:
        self.shape: tuple[int, ...] | None = None
        self.per_element = True
        self.err_sum: np.ndarray | None = None
        self.abs_err_sum: np.ndarray | None = None
        self.calls = 0
        self.count = 0
        self.g_err = 0.0
        self.g_abs_err = 0.0
        self.g_err_lsb = 0.0
        self.clipped = 0
        self.steps: list[float] = []
        self.per_scene_mean_err: list[float] = []
        self.per_scene_mean_abs_err: list[float] = []
        edges = np.linspace(-127.5, 127.5, self.VALUE_BINS + 1)
        self.value_edges = edges
        self.value_err = np.zeros(self.VALUE_BINS)
        self.value_count = np.zeros(self.VALUE_BINS)
        self.frac_err = np.zeros(self.FRAC_BINS)
        self.frac_count = np.zeros(self.FRAC_BINS)

    def update(self, x: torch.Tensor, x_q: torch.Tensor) -> None:
        """Add one call. ``x`` is the FP32 tensor and ``x_q`` its per-tensor INT8 round trip."""
        if x.ndim != 4 or x.numel() == 0:
            return
        x = x.detach().float()
        err = (x_q.detach().float() - x).double()
        step = float(x.abs().amax().clamp(min=1e-8).item() / 127.0)

        shape = tuple(x.shape)
        if self.shape is None:
            self.shape = shape
        elif shape != self.shape and self.per_element:
            # Scenes with different sizes can't share element sums; keep only global stats.
            self.per_element = False
            self.err_sum = self.abs_err_sum = None
        if self.per_element:
            e = err.cpu().numpy()
            if self.err_sum is None:
                self.err_sum = np.zeros(shape)
                self.abs_err_sum = np.zeros(shape)
            self.err_sum += e
            self.abs_err_sum += np.abs(e)

        n = x.numel()
        mean_err = err.mean().item()
        mean_abs = err.abs().mean().item()
        self.calls += 1
        self.count += n
        self.g_err += err.sum().item()
        self.g_abs_err += err.abs().sum().item()
        self.g_err_lsb += mean_err / step * n
        self.clipped += int(((x / step).round().abs() > 127).sum().item())
        self.steps.append(step)
        self.per_scene_mean_err.append(mean_err)
        self.per_scene_mean_abs_err.append(mean_abs)

        u = (x / step).double()
        e_lsb = (err / step).flatten()
        v_idx = torch.bucketize(u.flatten(), torch.as_tensor(self.value_edges[1:-1], device=u.device))
        self.value_err += torch.bincount(v_idx, weights=e_lsb, minlength=self.VALUE_BINS).cpu().numpy()
        self.value_count += torch.bincount(v_idx, minlength=self.VALUE_BINS).cpu().numpy()
        frac = (u - u.floor()).flatten()
        f_idx = (frac * self.FRAC_BINS).long().clamp(0, self.FRAC_BINS - 1)
        self.frac_err += torch.bincount(f_idx, weights=e_lsb, minlength=self.FRAC_BINS).cpu().numpy()
        self.frac_count += torch.bincount(f_idx, minlength=self.FRAC_BINS).cpu().numpy()

    def mean_err_map(self) -> np.ndarray | None:
        """Mean signed error per element over scenes, shape [N, D, H, W]."""
        if not self.per_element or self.err_sum is None or self.calls == 0:
            return None
        return self.err_sum / self.calls

    def finalize(self) -> dict[str, Any]:
        if self.calls == 0:
            return {}
        step = float(np.mean(self.steps))
        out: dict[str, Any] = {
            "shape": list(self.shape) if self.shape else None,
            "axes": list(_CV_AXES),
            "num_scenes": self.calls,
            "global": {
                "mean_err": self.g_err / self.count,
                "mean_abs_err": self.g_abs_err / self.count,
                "mean_err_lsb": self.g_err_lsb / self.count,
                "mean_step": step,
                "clip_frac": self.clipped / self.count,
            },
            "by_axis": {
                "scene": {
                    "mean_err": self.per_scene_mean_err,
                    "mean_abs_err": self.per_scene_mean_abs_err,
                    "step": self.steps,
                }
            },
        }
        mean_err = self.mean_err_map()
        if mean_err is not None:
            mean_abs = self.abs_err_sum / self.calls
            for i, name in enumerate(_CV_AXES):
                others = tuple(j for j in range(4) if j != i)
                out["by_axis"][name] = {
                    "mean_err": mean_err.mean(axis=others).tolist(),
                    "mean_abs_err": mean_abs.mean(axis=others).tolist(),
                }
            out["by_axis_pair"] = {"depth_x_view": mean_err.mean(axis=(2, 3)).T.tolist()}
        centers = 0.5 * (self.value_edges[:-1] + self.value_edges[1:])
        out["by_value_bin"] = {
            "center_lsb": centers.tolist(),
            "mean_err_lsb": (self.value_err / np.maximum(self.value_count, 1)).tolist(),
            "count": self.value_count.astype(int).tolist(),
        }
        out["by_step_position"] = {
            "center": ((np.arange(self.FRAC_BINS) + 0.5) / self.FRAC_BINS).tolist(),
            "mean_err_lsb": (self.frac_err / np.maximum(self.frac_count, 1)).tolist(),
            "count": self.frac_count.astype(int).tolist(),
        }
        return out


# ---------------------------------------------------------------------------
# Weight analysis
# ---------------------------------------------------------------------------


def _weight_as_float(w: torch.Tensor) -> torch.Tensor:
    """Return a detached FP32 tensor, dequantizing TorchAO tensors when needed."""
    raw = w.data if isinstance(w, nn.Parameter) else w
    if hasattr(raw, "dequantize"):
        return raw.dequantize().detach().float()
    return raw.detach().float()


def analyze_weights(
    model: nn.Module,
    quantized_fqns: set[str],
    include_conv: bool = False,
) -> dict[str, dict[str, Any]]:
    """Measure per-layer and per-channel weight distributions (FP32 or dequantized)."""
    results: dict[str, dict[str, Any]] = {}
    target_types = (nn.Linear, nn.Conv2d) if include_conv else (nn.Linear,)

    for fqn, mod in model.named_modules():
        if not isinstance(mod, target_types):
            continue
        w = _weight_as_float(mod.weight)
        # Reshape to [out_channels, in_features]
        w_2d = w.reshape(w.shape[0], -1)
        out_c, in_c = w_2d.shape

        w_flat = w_2d.reshape(-1)
        mean = w_flat.mean().item()
        std = w_flat.std(unbiased=False).item()
        w_min = w_flat.min().item()
        w_max = w_flat.max().item()
        absmax = max(abs(w_min), abs(w_max))
        var = max(std ** 2, 1e-18)
        m4 = ((w_flat.double() - mean) ** 4).mean().item()
        kurt = m4 / (var ** 2) - 3.0

        p01, p50, p99 = _safe_quantiles(w_flat, (0.01, 0.50, 0.99))
        abs_p99, abs_p999 = _safe_quantiles(w_flat.abs(), (0.99, 0.999))

        sqnr_tensor = _sqnr_db(w_2d, _sim_int8_per_tensor(w_2d))
        sqnr_per_out_ch = _sqnr_db(w_2d, _sim_int8_per_row(w_2d))

        out_absmax = w_2d.abs().amax(dim=1).cpu().numpy()
        out_std = w_2d.std(dim=1, unbiased=False).cpu().numpy()
        in_absmax = w_2d.abs().amax(dim=0).cpu().numpy()
        in_std = w_2d.std(dim=0, unbiased=False).cpu().numpy()

        sample_np = w_flat.cpu().numpy()
        if sample_np.size > 200_000:
            step = max(1, sample_np.size // 200_000)
            sample_np = sample_np[::step]
        hist_counts, hist_edges = np.histogram(sample_np, bins=128)

        results[fqn] = {
            "type": type(mod).__name__,
            "shape": list(w.shape),
            "quantized_by_config": fqn in quantized_fqns,
            "num_elements": int(w.numel()),
            "min": float(w_min),
            "max": float(w_max),
            "absmax": float(absmax),
            "mean": float(mean),
            "std": float(std),
            "p01": float(p01),
            "p50": float(p50),
            "p99": float(p99),
            "abs_p99": float(abs_p99),
            "abs_p999": float(abs_p999),
            "outlier_ratio_std": float(absmax / max(std, 1e-12)),
            "outlier_ratio_p999": float(absmax / max(abs_p999, 1e-12)),
            "excess_kurtosis": float(kurt),
            "sqnr_int8_per_tensor_db": float(sqnr_tensor),
            "sqnr_int8_per_channel_db": float(sqnr_per_out_ch),
            "out_channels": int(out_c),
            "in_channels": int(in_c),
            "out_channel_absmax": out_absmax.tolist(),
            "out_channel_std": out_std.tolist(),
            "in_channel_absmax": in_absmax.tolist(),
            "in_channel_std": in_std.tolist(),
            "out_ch_max_to_median_absmax": float(
                np.max(out_absmax) / max(float(np.median(out_absmax)), 1e-12)
            ),
            "hist_counts": hist_counts.tolist(),
            "hist_edges": hist_edges.tolist(),
        }

    return results


def compare_weights(
    fp32_model: nn.Module,
    q_model: nn.Module,
    include_conv: bool = False,
) -> dict[str, dict[str, float]]:
    """Measure direct per-layer FP32 vs dequantized weight error."""
    target_types = (nn.Linear, nn.Conv2d) if include_conv else (nn.Linear,)
    q_modules = dict(q_model.named_modules())
    diffs: dict[str, dict[str, float]] = {}

    for fqn, mod in fp32_model.named_modules():
        if not isinstance(mod, target_types):
            continue
        q_mod = q_modules.get(fqn)
        if q_mod is None or not hasattr(q_mod, "weight"):
            continue
        w_fp = _weight_as_float(mod.weight)
        w_q = _weight_as_float(q_mod.weight)
        abs_diff = (w_fp - w_q).abs()
        cos = F.cosine_similarity(w_fp.reshape(-1), w_q.reshape(-1), dim=0).item()
        diffs[fqn] = {
            "actual_sqnr_db": float(_sqnr_db(w_fp, w_q)),
            "max_abs_diff": float(abs_diff.max().item()),
            "mean_abs_diff": float(abs_diff.mean().item()),
            "cosine_sim": float(cos),
        }
    return diffs


# ---------------------------------------------------------------------------
# Activation + Cost-Volume hooks
# ---------------------------------------------------------------------------


def _tensor_to_2d_channels_last(t: torch.Tensor) -> torch.Tensor:
    """Convert [..., C] (Linear) or [N, C, H, W] (Conv2d) into [N_tokens, C]."""
    if t.ndim == 4:
        return t.permute(0, 2, 3, 1).reshape(-1, t.shape[1])
    if t.ndim >= 2:
        return t.reshape(-1, t.shape[-1])
    return t.reshape(1, -1)


class DistributionCollector:
    """Non-invasive forward hooks for activations and cost volumes."""

    def __init__(
        self,
        model: nn.Module,
        model_name: str,
        quantized_fqns: set[str],
        include_conv: bool = False,
        cost_volume_only: bool = False,
    ) -> None:
        self.model = model
        self.cost_volume_only = cost_volume_only
        self.model_name = model_name.lower()
        self.quantized_fqns = quantized_fqns
        self.include_conv = include_conv

        self.act_stats: dict[str, StreamingChannelStats] = {}
        self.act_meta: dict[str, dict[str, Any]] = {}
        self.cv_stats: dict[str, StreamingChannelStats] = {}
        self.cv_softmax_diagnostics: dict[str, list[dict[str, float]]] = {}
        self.capture_last_cv: bool = False
        self.last_cv_tensors: dict[str, torch.Tensor] = {}
        self.cv_bias: dict[str, QuantBiasStats] = {}
        self._handles: list[Any] = []

    def attach(self) -> None:
        if self.cost_volume_only:
            self._attach_cost_volume_hooks()
            return
        target_types = (nn.Linear, nn.Conv2d) if self.include_conv else (nn.Linear,)
        for fqn, mod in self.model.named_modules():
            if not isinstance(mod, target_types):
                continue
            in_c = mod.in_features if isinstance(mod, nn.Linear) else mod.in_channels
            self.act_stats[fqn] = StreamingChannelStats(num_channels=in_c)
            self.act_meta[fqn] = {
                "type": type(mod).__name__,
                "quantized_by_config": fqn in self.quantized_fqns,
            }
            self._handles.append(
                mod.register_forward_pre_hook(self._make_act_hook(fqn, isinstance(mod, nn.Conv2d)))
            )

        self._attach_cost_volume_hooks()

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _make_act_hook(self, fqn: str, is_conv: bool):
        stats = self.act_stats[fqn]

        def hook(_module, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                return
            x = inputs[0]
            if is_conv and x.ndim == 4:
                x_2d = x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])
            else:
                x_2d = _tensor_to_2d_channels_last(x)
            stats.update(x_2d)

        return hook

    def _record_cv_tensor(self, key: str, tensor_nchw: torch.Tensor) -> None:
        """Record a [N, C_or_D, H, W] cost-volume or feature tensor."""
        c = tensor_nchw.shape[1]
        if key not in self.cv_stats:
            self.cv_stats[key] = StreamingChannelStats(num_channels=c)
        t_fp = tensor_nchw.detach().float()
        if self.capture_last_cv:
            self.last_cv_tensors[key] = t_fp.cpu()
        x_2d = t_fp.permute(0, 2, 3, 1).reshape(-1, c)
        self.cv_stats[key].update(x_2d)

    def _record_depth_logits_diagnostics(self, key: str, logits_ndhw: torch.Tensor) -> None:
        """Measure softmax entropy & INT8 perturbation on depth logits / raw cost volume."""
        x = logits_ndhw.detach().float()
        x_q = _sim_int8_per_tensor(x)
        self.cv_bias.setdefault(key, QuantBiasStats()).update(x, x_q)
        p_fp = F.softmax(x, dim=1)
        p_q = F.softmax(x_q, dim=1)
        top1_agree = (x.argmax(dim=1) == x_q.argmax(dim=1)).float().mean().item()
        kl = (p_fp * (p_fp.clamp(min=1e-9).log() - p_q.clamp(min=1e-9).log())).sum(dim=1).mean().item()
        entropy = -(p_fp * p_fp.clamp(min=1e-9).log()).sum(dim=1).mean().item()
        cos = F.cosine_similarity(x.reshape(-1), x_q.reshape(-1), dim=0).item()
        self.cv_softmax_diagnostics.setdefault(key, []).append(
            {
                "sqnr_int8_per_tensor_db": _sqnr_db(x, x_q),
                "cosine_sim_int8": float(cos),
                "argmax_agreement_int8": float(top1_agree),
                "softmax_kl_div_int8": float(kl),
                "softmax_entropy": float(entropy),
            }
        )

    def _attach_cost_volume_hooks(self) -> None:
        encoder = getattr(self.model, "encoder", None)
        dp = getattr(encoder, "depth_predictor", None)
        if dp is None:
            return

        # DepthSplat: MultiViewUniMatch
        if hasattr(dp, "regressor") and isinstance(dp.regressor, nn.ModuleList):
            num_d_base = getattr(dp, "num_depth_candidates", 128)
            for scale_idx, reg in enumerate(dp.regressor):
                curr_d = num_d_base // (4 ** scale_idx)

                def _make_reg_hook(s_idx: int, d_ch: int):
                    def hook(_mod, inputs):
                        if not inputs or not torch.is_tensor(inputs[0]):
                            return
                        concat = inputs[0]  # [BV, D + C_cnn + C_mv + C_mono, H, W]
                        cv = concat[:, :d_ch]
                        self._record_cv_tensor(f"raw_cost_volume_scale{s_idx}", cv)
                        self._record_depth_logits_diagnostics(f"raw_cost_volume_scale{s_idx}", cv)

                    return hook

                self._handles.append(reg.register_forward_pre_hook(_make_reg_hook(scale_idx, curr_d)))

            if hasattr(dp, "depth_head") and isinstance(dp.depth_head, nn.ModuleList):
                for scale_idx, head in enumerate(dp.depth_head):

                    def _make_head_hook(s_idx: int):
                        def hook(_mod, _inputs, output):
                            if torch.is_tensor(output):
                                self._record_cv_tensor(f"refined_depth_logits_scale{s_idx}", output)
                                self._record_depth_logits_diagnostics(
                                    f"refined_depth_logits_scale{s_idx}", output
                                )

                        return hook

                    self._handles.append(head.register_forward_hook(_make_head_hook(scale_idx)))

            if hasattr(dp, "transformer"):

                def _mv_feat_hook(_mod, _inputs, output):
                    # MultiViewFeatureTransformer returns list of [B, C, H, W]
                    if isinstance(output, (list, tuple)) and output and torch.is_tensor(output[0]):
                        stacked = torch.cat(list(output), dim=0)
                        self._record_cv_tensor("cv_input_mv_features", stacked)

                self._handles.append(dp.transformer.register_forward_hook(_mv_feat_hook))

        # MVSplat: DepthPredictorMultiView
        elif hasattr(dp, "corr_refine_net") or hasattr(dp, "corr_project"):
            num_d = getattr(dp, "num_depth_candidates", 128)
            target_mod = getattr(dp, "corr_project", None) if getattr(dp, "wo_cost_volume_refine", False) else getattr(dp, "corr_refine_net", None)
            if target_mod is not None:
                def _mvsplat_cv_hook(_mod, inputs):
                    if not inputs or not torch.is_tensor(inputs[0]):
                        return
                    raw_in = inputs[0]  # [vB, D + C, H, W]
                    if not getattr(dp, "wo_cost_volume", False) and raw_in.shape[1] > num_d:
                        cv = raw_in[:, :num_d]
                        feat = raw_in[:, num_d:]
                        self._record_cv_tensor("raw_cost_volume_scale0", cv)
                        self._record_depth_logits_diagnostics("raw_cost_volume_scale0", cv)
                        self._record_cv_tensor("cv_input_mv_features", feat)

                self._handles.append(target_mod.register_forward_pre_hook(_mvsplat_cv_hook))

            if hasattr(dp, "depth_head_lowres"):

                def _mvsplat_head_hook(_mod, _inputs, output):
                    if torch.is_tensor(output):
                        self._record_cv_tensor("refined_depth_logits_scale0", output)
                        self._record_depth_logits_diagnostics("refined_depth_logits_scale0", output)

                self._handles.append(dp.depth_head_lowres.register_forward_hook(_mvsplat_head_hook))

    def finalize(self) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        act_out: dict[str, dict[str, Any]] = {}
        for fqn, st in self.act_stats.items():
            d = st.finalize()
            if d:
                d.update(self.act_meta[fqn])
                act_out[fqn] = d

        cv_out: dict[str, dict[str, Any]] = {}
        for key, st in self.cv_stats.items():
            d = st.finalize()
            if d:
                diags = self.cv_softmax_diagnostics.get(key)
                if diags:
                    d["int8_diagnostics"] = {
                        k: float(sum(row[k] for row in diags) / len(diags)) for k in diags[0]
                    }
                bias = self.cv_bias.get(key)
                if bias is not None:
                    d["int8_bias"] = bias.finalize()
                cv_out[key] = d
        return act_out, cv_out


class PairedCostVolumeComparator:
    """Accumulates direct Before (FP32) vs After (Quantized) error stats on cost-volume tensors."""

    def __init__(self) -> None:
        self._calls: dict[str, int] = {}
        self._sqnr_sum: dict[str, float] = {}
        self._cos_sum: dict[str, float] = {}
        self._max_abs: dict[str, float] = {}
        self._mean_abs_sum: dict[str, float] = {}
        self._ch_mse_sum: dict[str, np.ndarray] = {}
        self._ch_count: dict[str, int] = {}
        self._ch_max_abs: dict[str, np.ndarray] = {}
        self._ch_diff_mean_sum: dict[str, np.ndarray] = {}
        self._top1_agree_sum: dict[str, float] = {}
        self._kl_sum: dict[str, float] = {}

    def update(self, key: str, fp_nchw: torch.Tensor, q_nchw: torch.Tensor) -> None:
        if fp_nchw.shape != q_nchw.shape:
            return
        fp = fp_nchw.detach().float()
        q = q_nchw.detach().float()
        diff = q - fp
        abs_diff = diff.abs()

        c = fp.shape[1]
        diff_2d = diff.permute(0, 2, 3, 1).reshape(-1, c)
        n = diff_2d.shape[0]
        if key not in self._calls:
            self._calls[key] = 0
            self._sqnr_sum[key] = 0.0
            self._cos_sum[key] = 0.0
            self._max_abs[key] = 0.0
            self._mean_abs_sum[key] = 0.0
            self._ch_mse_sum[key] = np.zeros(c, dtype=np.float64)
            self._ch_count[key] = 0
            self._ch_max_abs[key] = np.zeros(c, dtype=np.float64)
            self._ch_diff_mean_sum[key] = np.zeros(c, dtype=np.float64)

        self._calls[key] += 1
        self._sqnr_sum[key] += _sqnr_db(fp, q)
        self._cos_sum[key] += F.cosine_similarity(
            fp.reshape(-1), q.reshape(-1), dim=0
        ).item()
        self._max_abs[key] = max(self._max_abs[key], float(abs_diff.max().item()))
        self._mean_abs_sum[key] += float(abs_diff.mean().item())
        self._ch_mse_sum[key] += (diff_2d.double() ** 2).sum(dim=0).numpy()
        self._ch_diff_mean_sum[key] += diff_2d.double().sum(dim=0).numpy()
        self._ch_count[key] += n
        self._ch_max_abs[key] = np.maximum(
            self._ch_max_abs[key], diff_2d.abs().amax(dim=0).numpy()
        )

        # Depth-candidate softmax / argmax agreement for cost volumes & depth logits.
        if "input" not in key:
            p_fp = F.softmax(fp, dim=1)
            p_q = F.softmax(q, dim=1)
            top1 = (fp.argmax(dim=1) == q.argmax(dim=1)).float().mean().item()
            kl = (
                p_fp * (p_fp.clamp(min=1e-9).log() - p_q.clamp(min=1e-9).log())
            ).sum(dim=1).mean().item()
            self._top1_agree_sum[key] = self._top1_agree_sum.get(key, 0.0) + float(top1)
            self._kl_sum[key] = self._kl_sum.get(key, 0.0) + float(kl)

    def finalize(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for key, calls in self._calls.items():
            cnt = max(self._ch_count[key], 1)
            ch_rmse = np.sqrt(self._ch_mse_sum[key] / cnt)
            ch_mean_shift = self._ch_diff_mean_sum[key] / cnt
            entry: dict[str, Any] = {
                "actual_sqnr_db": float(self._sqnr_sum[key] / calls),
                "actual_cosine_sim": float(self._cos_sum[key] / calls),
                "max_abs_diff": float(self._max_abs[key]),
                "mean_abs_diff": float(self._mean_abs_sum[key] / calls),
                "channel_rmse": ch_rmse.tolist(),
                "channel_max_abs_diff": self._ch_max_abs[key].tolist(),
                "channel_mean_shift": ch_mean_shift.tolist(),
            }
            if key in self._top1_agree_sum:
                entry["actual_argmax_agreement"] = float(self._top1_agree_sum[key] / calls)
                entry["actual_softmax_kl_div"] = float(self._kl_sum[key] / calls)
            out[key] = entry
        return out


# ---------------------------------------------------------------------------
# Quantization verification (confirms quantized tensors/paths run at inference)
# ---------------------------------------------------------------------------


@torch.no_grad()
def verify_quantization(
    fp32_model: nn.Module,
    experiment: ExperimentConfig,
    weights_path: Path,
    sample_batch: dict,
) -> tuple[dict[str, Any], set[str], nn.Module]:
    """Quantize a second copy with quantize_model() and verify quantized inference."""
    q_model = quantize_model(experiment, weights_path, device="cuda")
    q_model.eval()

    quantized_modules: list[dict[str, Any]] = []
    fp32_linear_count = 0
    total_linear_params = 0
    quantized_linear_params = 0

    for fqn, mod in q_model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        w = mod.weight
        w_cls = type(w.data).__name__ if isinstance(w, nn.Parameter) else type(w).__name__
        w_inner_cls = type(w).__name__
        is_quant = (
            w_cls != "Tensor"
            or "Int8" in w_cls
            or "Int4" in w_cls
            or "Float8" in w_cls
            or "AffineQuantized" in w_cls
            or hasattr(w.data, "qdata")
            or hasattr(w, "qdata")
        )
        n_params = w.numel()
        total_linear_params += n_params
        if is_quant:
            quantized_linear_params += n_params
            qdata_dtype = None
            raw = w.data if isinstance(w, nn.Parameter) else w
            if hasattr(raw, "qdata"):
                qdata_dtype = str(raw.qdata.dtype)
            act_quant = getattr(raw, "act_quant_kwargs", None)
            quantized_modules.append(
                {
                    "fqn": fqn,
                    "shape": list(w.shape),
                    "weight_tensor_class": w_cls,
                    "param_class": w_inner_cls,
                    "qdata_dtype": qdata_dtype,
                    "has_dynamic_act_quant": act_quant is not None,
                    "act_quant_kwargs": repr(act_quant) if act_quant is not None else None,
                }
            )
        else:
            fp32_linear_count += 1

    dp = getattr(getattr(q_model, "encoder", None), "depth_predictor", None)
    cv_quant_attr = getattr(dp, "cost_volume_quant", None) if dp is not None else None

    # Compare FP32 vs quantized forward outputs on the exact same scene.
    fp_out = run_scene(fp32_model, sample_batch)
    q_out = run_scene(q_model, sample_batch)
    diff = (fp_out["pred"].float() - q_out["pred"].float()).abs()
    pred_cos = F.cosine_similarity(
        fp_out["pred"].float().reshape(-1), q_out["pred"].float().reshape(-1), dim=0
    ).item()

    report = {
        "config_model_name": experiment.model_name,
        "config_experiment_name": experiment.experiment_name,
        "cost_volume_quantization_config": experiment.cost_volume_quantization,
        "depth_predictor_cost_volume_quant_attr": cv_quant_attr,
        "quantized_linear_count": len(quantized_modules),
        "fp32_linear_count": fp32_linear_count,
        "quantized_linear_param_fraction": (
            quantized_linear_params / max(total_linear_params, 1)
        ),
        "sample_scene_pred_max_abs_diff": float(diff.max().item()),
        "sample_scene_pred_mean_abs_diff": float(diff.mean().item()),
        "sample_scene_pred_cosine_sim": float(pred_cos),
        "outputs_differ_from_fp32": bool(diff.max().item() > 0.0),
        "quantized_modules": quantized_modules,
    }
    quantized_fqns = {m["fqn"] for m in quantized_modules}
    return report, quantized_fqns, q_model


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def _short_label(fqn: str) -> str:
    s = fqn
    for prefix in (
        "encoder.depth_predictor.pretrained.blocks.",
        "encoder.depth_predictor.transformer.layers.",
        "encoder.backbone.transformer.layers.",
        "encoder.depth_predictor.",
        "encoder.",
    ):
        if s.startswith(prefix):
            tag = {
                "encoder.depth_predictor.pretrained.blocks.": "dino.b",
                "encoder.depth_predictor.transformer.layers.": "mvtr.l",
                "encoder.backbone.transformer.layers.": "mvtr.l",
                "encoder.depth_predictor.": "dp.",
                "encoder.": "enc.",
            }[prefix]
            return tag + s[len(prefix):]
    return s


def _style_xticks(ax, labels: list[str], max_ticks: int = 40) -> None:
    n = len(labels)
    if n == 0:
        return
    step = max(1, math.ceil(n / max_ticks))
    idxs = list(range(0, n, step))
    ax.set_xticks(idxs)
    ax.set_xticklabels([labels[i] for i in idxs], rotation=75, ha="right", fontsize=7)


def plot_by_layer(
    stats: dict[str, dict[str, Any]],
    title: str,
    out_path: Path,
    *,
    is_weight: bool,
    q_stats: dict[str, dict[str, Any]] | None = None,
    weight_diff: dict[str, dict[str, float]] | None = None,
) -> None:
    if not stats:
        return
    fqns = list(stats.keys())
    labels = [_short_label(f) for f in fqns]
    x = np.arange(len(fqns))
    has_q = q_stats is not None and any(f in q_stats for f in fqns)

    mins = np.array([stats[f]["min"] for f in fqns])
    maxs = np.array([stats[f]["max"] for f in fqns])
    p01 = np.array([stats[f]["p01"] for f in fqns])
    p99 = np.array([stats[f]["p99"] for f in fqns])
    stds = np.array([stats[f]["std"] for f in fqns])
    out_std = np.array([stats[f]["outlier_ratio_std"] for f in fqns])
    out_p999 = np.array([stats[f]["outlier_ratio_p999"] for f in fqns])
    kurt = np.array([stats[f]["excess_kurtosis"] for f in fqns])
    sqnr_t = np.array([stats[f]["sqnr_int8_per_tensor_db"] for f in fqns])
    sqnr_g_key = "sqnr_int8_per_channel_db" if is_weight else "sqnr_int8_per_row_db"
    sqnr_g = np.array([stats[f][sqnr_g_key] for f in fqns])
    is_q = np.array([stats[f].get("quantized_by_config", False) for f in fqns])

    if has_q:
        q_mins = np.array([q_stats.get(f, stats[f])["min"] for f in fqns])
        q_maxs = np.array([q_stats.get(f, stats[f])["max"] for f in fqns])
        q_p01 = np.array([q_stats.get(f, stats[f])["p01"] for f in fqns])
        q_p99 = np.array([q_stats.get(f, stats[f])["p99"] for f in fqns])
        q_stds = np.array([q_stats.get(f, stats[f])["std"] for f in fqns])
        q_out_std = np.array([q_stats.get(f, stats[f])["outlier_ratio_std"] for f in fqns])
        q_kurt = np.array([q_stats.get(f, stats[f])["excess_kurtosis"] for f in fqns])
        q_sqnr_t = np.array([q_stats.get(f, stats[f])["sqnr_int8_per_tensor_db"] for f in fqns])
        q_sqnr_g = np.array([q_stats.get(f, stats[f])[sqnr_g_key] for f in fqns])

    fig_w = max(12.0, min(26.0, len(fqns) * 0.22))
    fig, axes = plt.subplots(3, 1, figsize=(fig_w, 11.5), sharex=True)

    # Panel 1: Value range (min/max, p1-p99, +-std)
    ax = axes[0]
    if has_q:
        dx = 0.18
        ax.vlines(x - dx, mins, maxs, color="#9ecae1", linewidth=0.9, label="Before (FP32) min / max")
        ax.vlines(x - dx, p01, p99, color="#1f77b4", linewidth=2.4, label="Before (FP32) p1 – p99")
        ax.vlines(x + dx, q_mins, q_maxs, color="#fdae6b", linewidth=0.9, label="After (Quant) min / max")
        ax.vlines(x + dx, q_p01, q_p99, color="#e6550d", linewidth=2.4, label="After (Quant) p1 – p99")
        ax.plot(x, stds, color="#1f77b4", linewidth=1.1, alpha=0.85, label="Before +std")
        ax.plot(x, q_stds, color="#e6550d", linewidth=1.1, linestyle="--", alpha=0.85, label="After +std")
    else:
        ax.vlines(x, mins, maxs, color="#9aa5b1", linewidth=1.0, label="min / max")
        colors = np.where(is_q, "#1f77b4", "#ff7f0e")
        ax.vlines(x, p01, p99, colors=colors, linewidth=3.0, label="p1 – p99 (blue=quantized, orange=fp32)")
        ax.plot(x, stds, color="#2ca02c", linewidth=1.2, alpha=0.85, label="+std")
    ax.axhline(0.0, color="black", linewidth=0.5, alpha=0.4)
    ax.set_ylabel("Value")
    ax.set_title(title + (" — Before (FP32) vs After (Quantized)" if has_q else ""))
    ax.legend(loc="upper right", fontsize=7.5, ncol=2 if has_q else 1)
    ax.grid(True, alpha=0.25)

    # Panel 2: Outlier ratios & kurtosis
    ax = axes[1]
    if has_q:
        ax.plot(x, out_std, color="#1f77b4", marker="o", markersize=2.2, linewidth=1.2, label="Before absmax / std")
        ax.plot(x, q_out_std, color="#e6550d", marker="s", markersize=2.2, linewidth=1.2, linestyle="--", label="After absmax / std")
    else:
        ax.plot(x, out_std, marker="o", markersize=2.5, linewidth=1.2, label="absmax / std")
        ax.plot(x, out_p999, marker="s", markersize=2.5, linewidth=1.2, label="absmax / p99.9(|x|)")
    ax.set_ylabel("Outlier Ratio")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(
        x,
        np.maximum(kurt, 1e-2),
        color="#d62728",
        alpha=0.7,
        linewidth=1.1,
        linestyle="-" if has_q else "--",
        label="Before excess kurtosis" if has_q else "excess kurtosis",
    )
    if has_q:
        ax2.plot(
            x,
            np.maximum(q_kurt, 1e-2),
            color="#9467bd",
            alpha=0.8,
            linewidth=1.1,
            linestyle=":",
            label="After excess kurtosis",
        )
    ax2.set_ylabel("Excess Kurtosis", color="#d62728")
    ax2.set_yscale("log")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.5, ncol=2 if has_q else 1)

    # Panel 3: SQNR (simulated + actual before-vs-after when available)
    ax = axes[2]
    g_label = "per-channel" if is_weight else "per-token"
    if has_q and is_weight and weight_diff:
        actual_sqnr = np.array([
            min(weight_diff[f]["actual_sqnr_db"], 60.0) if f in weight_diff else np.nan for f in fqns
        ])
        ax.plot(x, sqnr_t, color="#1f77b4", alpha=0.55, linewidth=1.0, label="FP32 sim INT8 per-tensor SQNR")
        ax.plot(x, sqnr_g, color="#2ca02c", alpha=0.65, linewidth=1.1, linestyle="--", label=f"FP32 sim INT8 {g_label} SQNR")
        ax.plot(x, actual_sqnr, color="#d62728", marker="o", markersize=2.5, linewidth=1.4, label="Actual Before vs After SQNR (dB)")
    elif has_q:
        ax.plot(x, sqnr_t, color="#1f77b4", marker="o", markersize=2.0, linewidth=1.1, label="Before per-tensor SQNR")
        ax.plot(x, q_sqnr_t, color="#e6550d", marker="o", markersize=2.0, linewidth=1.1, linestyle="--", label="After per-tensor SQNR")
        ax.plot(x, sqnr_g, color="#2ca02c", marker="s", markersize=2.0, linewidth=1.1, label=f"Before {g_label} SQNR")
        ax.plot(x, q_sqnr_g, color="#9467bd", marker="s", markersize=2.0, linewidth=1.1, linestyle="--", label=f"After {g_label} SQNR")
    else:
        ax.plot(x, sqnr_t, marker="o", markersize=2.5, linewidth=1.2, label="INT8 per-tensor SQNR (dB)")
        ax.plot(x, sqnr_g, marker="s", markersize=2.5, linewidth=1.2, label=f"INT8 {g_label} SQNR (dB)")
    ax.axhline(30.0, color="gray", linestyle=":", linewidth=0.9, label="30 dB reference")
    ax.set_ylabel("SQNR (dB)")
    ax.set_xlabel("Layer")
    ax.legend(loc="lower right", fontsize=7.5, ncol=2 if has_q else 1)
    ax.grid(True, alpha=0.25)
    _style_xticks(ax, labels)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_by_channel(
    stats: dict[str, dict[str, Any]],
    title: str,
    out_path: Path,
    *,
    absmax_key: str,
    std_key: str,
    q_stats: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Plot per-channel/embedding-dim heatmaps (grouped by channel dim) + profiles."""
    if not stats:
        return

    # Group layers by their channel dimension so heatmaps have uniform width.
    by_dim: dict[int, list[str]] = {}
    for fqn, d in stats.items():
        if absmax_key not in d:
            continue
        dim = len(d[absmax_key])
        by_dim.setdefault(dim, []).append(fqn)

    # Pick up to the 3 most common channel dimensions (e.g., 128, 384, 1024, 1536).
    top_dims = sorted(by_dim.keys(), key=lambda k: len(by_dim[k]), reverse=True)[:3]
    n_groups = len(top_dims)
    if n_groups == 0:
        return

    has_q = q_stats is not None and any(f in q_stats for d_fqns in by_dim.values() for f in d_fqns)
    n_cols = 3 if has_q else 2
    fig, axes = plt.subplots(n_groups, n_cols, figsize=(6.5 * n_cols, 4.2 * n_groups), squeeze=False)
    for row, dim in enumerate(top_dims):
        fqns = by_dim[dim]
        mat_absmax = np.array([stats[f][absmax_key] for f in fqns], dtype=np.float64)
        mat_std = np.array([stats[f][std_key] for f in fqns], dtype=np.float64)
        row_med = np.maximum(np.median(mat_absmax, axis=1, keepdims=True), 1e-12)
        mat_rel = mat_absmax / row_med

        if has_q:
            q_mat_absmax = np.array(
                [q_stats.get(f, stats[f])[absmax_key] for f in fqns], dtype=np.float64
            )
            q_mat_std = np.array(
                [q_stats.get(f, stats[f])[std_key] for f in fqns], dtype=np.float64
            )
            q_row_med = np.maximum(np.median(q_mat_absmax, axis=1, keepdims=True), 1e-12)
            q_mat_rel = q_mat_absmax / q_row_med
            vmax = max(float(np.percentile(mat_rel, 99.5)), float(np.percentile(q_mat_rel, 99.5)), 2.0)
        else:
            vmax = max(float(np.percentile(mat_rel, 99.5)), 2.0)

        y_step = max(1, len(fqns) // 12)
        y_idx = list(range(0, len(fqns), y_step))

        ax_h = axes[row, 0]
        im = ax_h.imshow(
            mat_rel,
            aspect="auto",
            interpolation="nearest",
            cmap="inferno",
            vmin=0.0,
            vmax=vmax,
        )
        prefix = "Before (FP32) — " if has_q else ""
        ax_h.set_title(f"{prefix}dim={dim} ({len(fqns)} layers): absmax / row-med", fontsize=9.5)
        ax_h.set_xlabel("Channel / Embedding Dimension")
        ax_h.set_ylabel("Layer Index")
        ax_h.set_yticks(y_idx)
        ax_h.set_yticklabels([_short_label(fqns[i]) for i in y_idx], fontsize=6.5)
        fig.colorbar(im, ax=ax_h, fraction=0.046, pad=0.04)

        if has_q:
            ax_hq = axes[row, 1]
            im_q = ax_hq.imshow(
                q_mat_rel,
                aspect="auto",
                interpolation="nearest",
                cmap="inferno",
                vmin=0.0,
                vmax=vmax,
            )
            ax_hq.set_title(f"After (Quant) — dim={dim} ({len(fqns)} layers): absmax / row-med", fontsize=9.5)
            ax_hq.set_xlabel("Channel / Embedding Dimension")
            ax_hq.set_ylabel("Layer Index")
            ax_hq.set_yticks(y_idx)
            ax_hq.set_yticklabels([_short_label(fqns[i]) for i in y_idx], fontsize=6.5)
            fig.colorbar(im_q, ax=ax_hq, fraction=0.046, pad=0.04)

        ax_p = axes[row, 2 if has_q else 1]
        ch = np.arange(dim)
        picks = sorted({0, len(fqns) // 2, len(fqns) - 1})
        palette = ["#1f77b4", "#2ca02c", "#d62728"]
        for ci, p in enumerate(picks):
            col = palette[ci % len(palette)]
            lbl = _short_label(fqns[p])
            ax_p.plot(
                ch,
                mat_absmax[p],
                color=col,
                linewidth=1.0,
                alpha=0.85,
                label=f"{lbl} (FP32)" if has_q else f"{lbl} (absmax)",
            )
            if has_q:
                ax_p.plot(
                    ch,
                    q_mat_absmax[p],
                    color=col,
                    linewidth=1.0,
                    linestyle="--",
                    alpha=0.75,
                    label=f"{lbl} (Quant)",
                )
        ax_p.plot(ch, mat_std.mean(axis=0), color="black", linewidth=1.2, linestyle="-", label="mean std (FP32)" if has_q else "mean std across layers")
        if has_q:
            ax_p.plot(ch, q_mat_std.mean(axis=0), color="gray", linewidth=1.2, linestyle=":", label="mean std (Quant)")
        ax_p.set_title(
            f"dim={dim}: Before (solid) vs After (dashed) profiles" if has_q
            else f"dim={dim}: per-channel absmax (early/mid/late) & mean std",
            fontsize=9.5,
        )
        ax_p.set_xlabel("Channel / Embedding Dimension")
        ax_p.set_ylabel("Magnitude")
        ax_p.legend(loc="upper right", fontsize=6.5, ncol=2 if has_q else 1)
        ax_p.grid(True, alpha=0.25)

    fig.suptitle(title + (" — Before (FP32) vs After (Quantized)" if has_q else ""), fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_cost_volumes(
    cv_stats: dict[str, dict[str, Any]],
    out_path: Path,
    *,
    q_cv_stats: dict[str, dict[str, Any]] | None = None,
    cv_pair_metrics: dict[str, dict[str, Any]] | None = None,
) -> None:
    if not cv_stats:
        return
    keys = list(cv_stats.keys())
    n = len(keys)
    has_q = q_cv_stats is not None and any(k in q_cv_stats for k in keys)
    n_cols = 3 if has_q else 2
    fig, axes = plt.subplots(n, n_cols, figsize=(6.3 * n_cols, 4.0 * n), squeeze=False)

    for row, key in enumerate(keys):
        d = cv_stats[key]
        qd = q_cv_stats.get(key) if has_q and q_cv_stats is not None else None
        pm = cv_pair_metrics.get(key) if cv_pair_metrics is not None else None

        ch = np.arange(d["num_channels"])
        c_min = np.array(d["channel_min"])
        c_max = np.array(d["channel_max"])
        c_mean = np.array(d["channel_mean"])
        c_std = np.array(d["channel_std"])
        dim_label = "Feature Channel (C)" if "input" in key else "Depth Candidate (D)"

        # Column 0: Per-channel / depth-candidate profile (Before vs After)
        ax_c = axes[row, 0]
        ax_c.fill_between(ch, c_min, c_max, color="#aec7e8", alpha=0.38, label="Before (FP32) min–max")
        ax_c.fill_between(ch, c_mean - c_std, c_mean + c_std, color="#1f77b4", alpha=0.45, label="Before mean ± std")
        ax_c.plot(ch, c_mean, color="#0b3c5d", linewidth=1.3, label="Before mean")
        if qd is not None:
            qc_min = np.array(qd["channel_min"])
            qc_max = np.array(qd["channel_max"])
            qc_mean = np.array(qd["channel_mean"])
            qc_std = np.array(qd["channel_std"])
            ax_c.plot(ch, qc_min, color="#e6550d", linewidth=0.8, linestyle=":", alpha=0.85, label="After (Quant) min/max")
            ax_c.plot(ch, qc_max, color="#e6550d", linewidth=0.8, linestyle=":", alpha=0.85)
            ax_c.fill_between(ch, qc_mean - qc_std, qc_mean + qc_std, color="#ff7f0e", alpha=0.28, label="After mean ± std")
            ax_c.plot(ch, qc_mean, color="#d62728", linewidth=1.2, linestyle="--", label="After mean")
            ax_c.set_title(
                f"{key}\nabsmax/std: {d['outlier_ratio_std']:.1f} → {qd['outlier_ratio_std']:.1f}  |  "
                f"kurt: {d['excess_kurtosis']:.1f} → {qd['excess_kurtosis']:.1f}",
                fontsize=9,
            )
        else:
            ax_c.set_title(
                f"{key}  |  absmax/std={d['outlier_ratio_std']:.1f}  kurt={d['excess_kurtosis']:.1f}  "
                f"INT8 SQNR={d['sqnr_int8_per_tensor_db']:.1f} dB",
                fontsize=9,
            )
        ax_c.set_xlabel(dim_label)
        ax_c.set_ylabel("Value")
        ax_c.legend(loc="upper right", fontsize=6.8, ncol=2 if qd is not None else 1)
        ax_c.grid(True, alpha=0.25)

        # Column 1: Value density histogram (Before vs After)
        ax_h = axes[row, 1]
        counts = np.array(d["hist_counts"], dtype=np.float64)
        edges = np.array(d["hist_edges"], dtype=np.float64)
        centers = 0.5 * (edges[:-1] + edges[1:])
        width = edges[1] - edges[0]
        density = counts / max(counts.sum() * width, 1e-12)
        ax_h.bar(centers, density, width=width, color="#1f77b4", alpha=0.55, label="Before (FP32)")

        if qd is not None:
            q_counts = np.array(qd["hist_counts"], dtype=np.float64)
            q_edges = np.array(qd["hist_edges"], dtype=np.float64)
            q_centers = 0.5 * (q_edges[:-1] + q_edges[1:])
            q_width = q_edges[1] - q_edges[0]
            q_density = q_counts / max(q_counts.sum() * q_width, 1e-12)
            ax_h.step(q_centers, q_density, where="mid", color="#e6550d", linewidth=1.4, label="After (Quant)")
            ax_h.fill_between(q_centers, q_density, step="mid", color="#ff7f0e", alpha=0.20)
            ax_h.legend(loc="upper right", fontsize=7.5)

        ax_h.set_yscale("log")
        if pm is not None:
            subtitle = (
                f"Actual FP32 vs Quant: SQNR={pm['actual_sqnr_db']:.1f} dB | "
                f"cos={pm['actual_cosine_sim']:.5f} | max|Δ|={pm['max_abs_diff']:.3f}"
            )
            if "actual_argmax_agreement" in pm:
                subtitle += (
                    f"\ntop1-agree={pm['actual_argmax_agreement']*100:.1f}% | "
                    f"KL={pm['actual_softmax_kl_div']:.2e}"
                )
        else:
            step_int8 = d["absmax"] / 127.0
            subtitle = f"INT8 step Δ={step_int8:.4g}"
            if "int8_diagnostics" in d:
                diag = d["int8_diagnostics"]
                subtitle += (
                    f" | top1-agree={diag['argmax_agreement_int8']*100:.1f}%"
                    f" | cos={diag['cosine_sim_int8']:.5f}"
                    f" | KL={diag['softmax_kl_div_int8']:.2e}"
                )
        ax_h.set_title(subtitle, fontsize=8.5)
        ax_h.set_xlabel("Value")
        ax_h.set_ylabel("Density (log)")
        ax_h.grid(True, alpha=0.25)

        # Column 2: Direct quantization error per channel / depth candidate
        if has_q:
            ax_e = axes[row, 2]
            if pm is not None:
                ch_rmse = np.array(pm["channel_rmse"])
                ch_max_d = np.array(pm["channel_max_abs_diff"])
                ch_shift = np.array(pm["channel_mean_shift"])
                ax_e.plot(ch, ch_rmse, color="#d62728", linewidth=1.3, label="RMSE (After − Before)")
                ax_e.plot(ch, ch_max_d, color="#ff7f0e", linewidth=1.0, linestyle="--", alpha=0.8, label="max |After − Before|")
                ax_e.plot(ch, np.abs(ch_shift), color="#1f77b4", linewidth=1.0, linestyle=":", label="|mean shift|")
                ax_e.set_yscale("log")
                ax_e.set_title(
                    f"Error (After − Before) | mean|Δ|={pm['mean_abs_diff']:.4f}",
                    fontsize=9,
                )
            elif qd is not None:
                ax_e.plot(ch, np.array(qd["channel_mean"]) - c_mean, color="#d62728", linewidth=1.2, label="mean(After) − mean(Before)")
                ax_e.set_title("Mean Shift (After − Before)", fontsize=9)
            ax_e.set_xlabel(dim_label)
            ax_e.set_ylabel("Error Magnitude")
            ax_e.legend(loc="upper right", fontsize=7.2)
            ax_e.grid(True, alpha=0.25)

    fig.suptitle(
        "Cost Volume & Input Feature Distributions — Before (FP32) vs After (Quantized)"
        if has_q
        else "Cost Volume & Input Feature Distributions",
        fontsize=13,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_cost_volume_bias_maps(collector: "DistributionCollector", out_dir: Path) -> list[Path]:
    """Write per-key bias maps.

    ``cv_bias_<key>.npz`` holds the full mean signed error [N, D, H, W] (float32). It can be
    several MB. ``cv_bias_<key>_maps.npz`` holds the small two-axis means, for download.
    """
    written: list[Path] = []
    for key, stats in collector.cv_bias.items():
        m = stats.mean_err_map()
        if m is None:
            continue
        full = out_dir / f"cv_bias_{key}.npz"
        np.savez_compressed(full, mean_err=m.astype(np.float32), axes=np.array(_CV_AXES))
        maps = out_dir / f"cv_bias_{key}_maps.npz"
        np.savez_compressed(
            maps,
            view_x_depth=m.mean(axis=(2, 3)).astype(np.float32),
            depth_x_H=m.mean(axis=(0, 3)).astype(np.float32),
            depth_x_W=m.mean(axis=(0, 2)).astype(np.float32),
            H_x_W=m.mean(axis=(0, 1)).astype(np.float32),
        )
        written += [full, maps]
    return written


def _bias_line(ax, y: list[float], band: list[float] | None, step: float, xlabel: str, title: str) -> None:
    x = np.arange(len(y))
    y_arr = np.asarray(y)
    if band is not None:
        b = np.asarray(band)
        ax.fill_between(x, -b, b, color="#c7c7c7", alpha=0.5, label="±mean |err|")
    ax.plot(x, y_arr, color="#d62728", linewidth=1.2, marker="o" if len(y) <= 32 else None, ms=3,
            label="mean signed err")
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    for s in (-0.5 * step, 0.5 * step):
        ax.axhline(s, color="#1f77b4", linestyle=":", linewidth=0.8)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("dequant − orig")
    ax.grid(True, alpha=0.25)


def _bias_heat(ax, fig, m: np.ndarray, xlabel: str, ylabel: str, title: str) -> None:
    lim = float(np.abs(m).max()) or 1e-12
    im = ax.imshow(m, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    fig.colorbar(im, ax=ax, shrink=0.9)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def plot_cost_volume_bias(
    cv_stats: dict[str, dict[str, Any]], collector: "DistributionCollector", out_dir: Path
) -> list[Path]:
    """Write ``07_cost_volume_quant_bias_<key>.png``, one figure per tensor."""
    written: list[Path] = []
    for key, d in cv_stats.items():
        b = d.get("int8_bias")
        if not b:
            continue
        g = b["global"]
        step = g["mean_step"]
        fig, axes = plt.subplots(2, 5, figsize=(27, 10), layout="constrained")
        top, bot = axes
        fig.suptitle(
            f"{key}: INT8 per-tensor quantize→dequantize bias (dequant − orig)\n"
            f"mean err={g['mean_err']:.3e} ({g['mean_err_lsb']:+.4f} LSB)   mean |err|={g['mean_abs_err']:.3e}   "
            f"step={step:.3e}   clip={g['clip_frac']:.2e}   scenes={b['num_scenes']}",
            fontsize=13,
        )

        by = b["by_axis"]
        for ax, name, label in zip(top[:4], ("depth", "H", "W", "view"),
                                   ("Depth candidate (D)", "Row (H)", "Column (W)", "View (N)")):
            if name in by:
                _bias_line(ax, by[name]["mean_err"], by[name]["mean_abs_err"], step, label, f"bias by {name}")
            else:
                ax.set_visible(False)
        sc = by["scene"]
        _bias_line(top[4], sc["mean_err"], sc["mean_abs_err"], step, "Scene", "bias by scene")

        m = collector.cv_bias[key].mean_err_map()
        if m is not None:
            _bias_heat(bot[0], fig, m.mean(axis=(0, 3)), "Row (H)", "Depth (D)", "mean err: D × H")
            _bias_heat(bot[1], fig, m.mean(axis=(0, 1)), "Column (W)", "Row (H)", "mean err: H × W")
            _bias_heat(bot[2], fig, m.mean(axis=(2, 3)), "Depth (D)", "View (N)", "mean err: view × D")
        else:
            for ax in bot[:3]:
                ax.set_visible(False)

        vb = b["by_value_bin"]
        cnt = np.asarray(vb["count"])
        keep = cnt > 0
        ax = bot[3]
        ax.bar(np.asarray(vb["center_lsb"])[keep], np.asarray(vb["mean_err_lsb"])[keep], width=3.6, color="#9467bd")
        ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
        ax.set_title("bias vs value (x / step)", fontsize=9)
        ax.set_xlabel("x / step (int8 level)")
        ax.set_ylabel("mean err (LSB)")
        ax.grid(True, alpha=0.25)

        sp = b["by_step_position"]
        ax = bot[4]
        ax.bar(sp["center"], sp["mean_err_lsb"], width=0.9 / len(sp["center"]), color="#2ca02c")
        ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
        ax.set_title("bias vs position inside one step", fontsize=9)
        ax.set_xlabel("frac(x / step)")
        ax.set_ylabel("mean err (LSB)")
        ax.grid(True, alpha=0.25)

        out_path = out_dir / f"07_cost_volume_quant_bias_{key}.png"
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        written.append(out_path)
    return written


def print_bias_summary(cv_stats: dict[str, dict[str, Any]]) -> None:
    for key, d in cv_stats.items():
        b = d.get("int8_bias")
        if not b:
            continue
        g = b["global"]
        line = (f"  {key}: mean err={g['mean_err']:+.3e} ({g['mean_err_lsb']:+.4f} LSB), "
                f"mean |err|={g['mean_abs_err']:.3e}, clip={g['clip_frac']:.1e}")
        depth = b["by_axis"].get("depth")
        if depth:
            arr = np.asarray(depth["mean_err"])
            i = int(np.abs(arr).argmax())
            line += f", worst depth D={i}: {arr[i]:+.3e}"
        print(line)


def plot_summary_histograms(
    weight_stats: dict[str, dict[str, Any]],
    act_stats: dict[str, dict[str, Any]],
    cv_stats: dict[str, dict[str, Any]],
    out_path: Path,
    *,
    q_weight_stats: dict[str, dict[str, Any]] | None = None,
    q_act_stats: dict[str, dict[str, Any]] | None = None,
    q_cv_stats: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Compare tail shapes and SQNR across weights, activations, and cost volumes (Before vs After)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    def _agg_stats(d: dict[str, dict[str, Any]]) -> tuple[list[float], list[float], list[float]]:
        kurt = [v["excess_kurtosis"] for v in d.values()]
        out_r = [v["outlier_ratio_p999"] for v in d.values()]
        sqnr = [v["sqnr_int8_per_tensor_db"] for v in d.values()]
        return kurt, out_r, sqnr

    has_q = any(x is not None and len(x) > 0 for x in (q_weight_stats, q_act_stats, q_cv_stats))
    groups = [
        ("Weights", weight_stats, q_weight_stats),
        ("Activations", act_stats, q_act_stats),
        ("Cost Volumes", cv_stats, q_cv_stats),
    ]
    names: list[str] = []
    kurts_fp, outs_fp, sqnrs_fp = [], [], []
    kurts_q, outs_q, sqnrs_q = [], [], []
    for name, g_fp, g_q in groups:
        if not g_fp:
            continue
        k, o, s = _agg_stats(g_fp)
        names.append(name)
        kurts_fp.append(k)
        outs_fp.append(o)
        sqnrs_fp.append(s)
        if has_q:
            kq, oq, sq = _agg_stats(g_q if g_q else g_fp)
            kurts_q.append(kq)
            outs_q.append(oq)
            sqnrs_q.append(sq)

    if not names:
        plt.close(fig)
        return

    def _grouped_box(ax, fp_data, q_data, ylabel: str, title: str, log_y: bool = False) -> None:
        if has_q:
            centers = np.arange(len(names)) * 2.2
            bp1 = ax.boxplot(
                fp_data,
                positions=centers - 0.38,
                widths=0.65,
                patch_artist=True,
                showfliers=True,
                boxprops=dict(facecolor="#aec7e8", edgecolor="#1f77b4"),
                medianprops=dict(color="#0b3c5d", linewidth=1.4),
            )
            bp2 = ax.boxplot(
                q_data,
                positions=centers + 0.38,
                widths=0.65,
                patch_artist=True,
                showfliers=True,
                boxprops=dict(facecolor="#ffbb78", edgecolor="#e6550d"),
                medianprops=dict(color="#a63603", linewidth=1.4),
            )
            ax.set_xticks(centers)
            ax.set_xticklabels(names)
            ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ["Before (FP32)", "After (Quant)"], loc="best", fontsize=8)
        else:
            ax.boxplot(fp_data, labels=names, showfliers=True)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        if log_y:
            ax.set_yscale("log")
        ax.grid(True, alpha=0.25)

    _grouped_box(
        axes[0],
        sqnrs_fp,
        sqnrs_q,
        "SQNR (dB) — higher = easier to quantize",
        "Simulated Per-Tensor INT8 SQNR (dB)",
    )
    _grouped_box(
        axes[1],
        outs_fp,
        outs_q,
        "Ratio (closer to 1 = fewer outliers)",
        "Outlier Ratio: absmax / p99.9(|x|)",
        log_y=True,
    )
    _grouped_box(
        axes[2],
        [np.maximum(k, 1e-2) for k in kurts_fp],
        [np.maximum(k, 1e-2) for k in kurts_q] if has_q else [],
        "Excess Kurtosis (log)",
        "Excess Kurtosis (Gaussian = 0)",
        log_y=True,
    )

    fig.suptitle(
        "Quantization Robustness Summary — Before (FP32) vs After (Quantized)"
        if has_q
        else "Quantization Robustness Summary Across Tensor Types",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--weights", type=Path, required=True, help="checkpoint path")
    parser.add_argument("--config", type=Path, help="quantization YAML (enables verification + tags quantized layers)")
    parser.add_argument("--model", help="model name (when omitting --config)")
    parser.add_argument("--experiment", help="Hydra experiment name (when omitting --config)")
    parser.add_argument("--num-scenes", type=int, default=5, help="number of test scenes to aggregate activations over")
    parser.add_argument("--include-conv", action="store_true", help="also measure Conv2d weights and activations")
    parser.add_argument("--skip-verify", action="store_true", help="skip quantized-vs-fp32 verification pass")
    parser.add_argument("--out-dir", type=Path, required=True, help="directory for plots and JSON stats")
    parser.add_argument(
        "--bias-only",
        action="store_true",
        help="only measure cost volumes and their INT8 bias; skip verification, weights, and layer activations",
    )
    args = parser.parse_args()

    if args.config is not None and (args.model or args.experiment):
        parser.error("--model and --experiment come from --config; pass one or the other")
    if args.config is None and not (args.model and args.experiment):
        parser.error("pass --config, or both --model and --experiment")

    args.weights = args.weights.resolve()
    if args.config is not None:
        args.config = args.config.resolve()
    args.out_dir = args.out_dir.resolve()
    return args


@torch.no_grad()
def main() -> None:
    args = parse_args()
    torch.set_float32_matmul_precision("high")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    experiment_cfg: ExperimentConfig | None = None
    if args.config is not None:
        experiment_cfg = load_config(args.config)
        model_name = experiment_cfg.model_name
        experiment_name = experiment_cfg.experiment_name
    else:
        model_name = args.model
        experiment_name = args.experiment

    reason = _UNSUPPORTED.get(model_name.strip().lower())
    if reason is not None:
        raise SystemExit(f"analyze_distributions.py does not support {model_name!r} yet. {reason}")

    # Load unquantized FP32 model first to measure true pre-quantization distributions.
    fp32_model = load_model(model_name, args.weights, experiment_name).to("cuda")
    fp32_model.eval()

    root = find_checkout(model_name.strip().lower())
    if root is None:
        raise SystemExit(f"Checkout not found under src/models for {model_name!r}.")
    hydra_exp = resolve_hydra_experiment(root, experiment_name)

    # Collect test scenes (remember test_batches chdirs into checkout root).
    batches = list(test_batches(root, hydra_exp, args.num_scenes))
    if not batches:
        raise SystemExit("No test scenes were loaded.")

    quantized_fqns: set[str] = set()
    q_model: nn.Module | None = None
    if experiment_cfg is not None and not args.bias_only:
        if not args.skip_verify:
            print("[1/4] Verifying quantization on scene 0...")
            verif, quantized_fqns, q_model = verify_quantization(
                fp32_model, experiment_cfg, args.weights, batches[0][1]
            )
            verif_path = args.out_dir / "quant_verification.json"
            verif_path.write_text(json.dumps(verif, indent=2))
            print(
                f"  quantized linears: {verif['quantized_linear_count']} "
                f"({verif['quantized_linear_param_fraction']*100:.1f}% of Linear params) | "
                f"cost_volume_quant={verif['depth_predictor_cost_volume_quant_attr']!r} | "
                f"pred max_abs_diff={verif['sample_scene_pred_max_abs_diff']:.6f} "
                f"(cos={verif['sample_scene_pred_cosine_sim']:.6f})"
            )
            print(f"  wrote {verif_path}")
        else:
            print("[1/4] Loading quantized model (skipping scene-0 verification)...")
            resolution = experiment_cfg.resolve(fp32_model)
            quantized_fqns = {
                fqn for fqn, cfg in resolution.assignments.items() if cfg is not None
            }
            q_model = quantize_model(experiment_cfg, args.weights, device="cuda")
            q_model.eval()

    q_weight_stats: dict[str, dict[str, Any]] | None = None
    weight_diff: dict[str, dict[str, float]] | None = None
    if args.bias_only:
        print("[2/4] Skipping weight distributions (--bias-only)")
        weight_stats: dict[str, dict[str, Any]] = {}
    else:
        print("[2/4] Measuring weight distributions (before & after quantization)..." if q_model is not None else "[2/4] Measuring weight distributions...")
        weight_stats = analyze_weights(fp32_model, quantized_fqns, include_conv=args.include_conv)
    if q_model is not None:
        q_weight_stats = analyze_weights(q_model, quantized_fqns, include_conv=args.include_conv)
        weight_diff = compare_weights(fp32_model, q_model, include_conv=args.include_conv)

    print(
        f"[3/4] Measuring activation & cost-volume distributions over {len(batches)} scenes"
        + (" (before & after quantization)..." if q_model is not None else "...")
    )
    collector = DistributionCollector(
        fp32_model,
        model_name=model_name,
        quantized_fqns=quantized_fqns,
        include_conv=args.include_conv,
        cost_volume_only=args.bias_only,
    )
    collector.capture_last_cv = q_model is not None
    collector.attach()

    q_collector: DistributionCollector | None = None
    cv_comparator: PairedCostVolumeComparator | None = None
    if q_model is not None:
        q_collector = DistributionCollector(
            q_model,
            model_name=model_name,
            quantized_fqns=quantized_fqns,
            include_conv=args.include_conv,
        )
        q_collector.capture_last_cv = True
        q_collector.attach()
        cv_comparator = PairedCostVolumeComparator()

    try:
        for idx, (scene, batch) in enumerate(batches):
            collector.last_cv_tensors.clear()
            run_scene(fp32_model, batch)
            if q_model is not None and q_collector is not None and cv_comparator is not None:
                q_collector.last_cv_tensors.clear()
                run_scene(q_model, batch)
                for key, fp_t in collector.last_cv_tensors.items():
                    q_t = q_collector.last_cv_tensors.get(key)
                    if q_t is not None:
                        cv_comparator.update(key, fp_t, q_t)
                collector.last_cv_tensors.clear()
                q_collector.last_cv_tensors.clear()
            print(f"  [{idx + 1}/{len(batches)}] {scene}")
    finally:
        collector.remove()
        if q_collector is not None:
            q_collector.remove()

    act_stats, cv_stats = collector.finalize()
    q_act_stats: dict[str, dict[str, Any]] | None = None
    q_cv_stats: dict[str, dict[str, Any]] | None = None
    cv_pair_metrics: dict[str, dict[str, Any]] | None = None
    if q_collector is not None and cv_comparator is not None:
        q_act_stats, q_cv_stats = q_collector.finalize()
        cv_pair_metrics = cv_comparator.finalize()
    print("  INT8 quantize->dequantize bias (dequant - orig):")
    print_bias_summary(cv_stats)
    for path in save_cost_volume_bias_maps(collector, args.out_dir):
        print(f"  wrote {path}")

    if q_model is not None:
        del q_model
        torch.cuda.empty_cache()

    stats_payload: dict[str, Any] = {
        "model": model_name,
        "experiment": hydra_exp,
        "config": str(args.config) if args.config else None,
        "num_scenes": len(batches),
        "weights": weight_stats,
        "activations": act_stats,
        "cost_volumes": cv_stats,
    }
    if q_weight_stats is not None:
        stats_payload["quantized"] = {
            "weights": q_weight_stats,
            "activations": q_act_stats,
            "cost_volumes": q_cv_stats,
        }
        stats_payload["before_after_comparison"] = {
            "weights": weight_diff,
            "cost_volumes": cv_pair_metrics,
        }
    stats_path = args.out_dir / "stats.json"
    stats_path.write_text(json.dumps(stats_payload, indent=2))
    print(f"  wrote {stats_path}")

    print("[4/4] Rendering plots...")
    for path in plot_cost_volume_bias(cv_stats, collector, args.out_dir):
        print(f"  wrote {path}")
    if args.bias_only:
        plot_cost_volumes(cv_stats, args.out_dir / "05_cost_volume_distributions.png")
        print(f"Done. Plots and stats written to {args.out_dir}")
        return
    plot_by_layer(
        weight_stats,
        f"{model_name} ({hydra_exp}) — Weight Distributions by Layer",
        args.out_dir / "01_weights_by_layer.png",
        is_weight=True,
        q_stats=q_weight_stats,
        weight_diff=weight_diff,
    )
    plot_by_channel(
        weight_stats,
        f"{model_name} ({hydra_exp}) — Weight Distributions by Output Channel",
        args.out_dir / "02_weights_by_channel.png",
        absmax_key="out_channel_absmax",
        std_key="out_channel_std",
        q_stats=q_weight_stats,
    )
    plot_by_layer(
        act_stats,
        f"{model_name} ({hydra_exp}) — Input Activation Distributions by Layer",
        args.out_dir / "03_activations_by_layer.png",
        is_weight=False,
        q_stats=q_act_stats,
    )
    plot_by_channel(
        act_stats,
        f"{model_name} ({hydra_exp}) — Input Activation Distributions by Embedding / Channel Dim",
        args.out_dir / "04_activations_by_channel.png",
        absmax_key="channel_absmax",
        std_key="channel_std",
        q_stats=q_act_stats,
    )
    plot_cost_volumes(
        cv_stats,
        args.out_dir / "05_cost_volume_distributions.png",
        q_cv_stats=q_cv_stats,
        cv_pair_metrics=cv_pair_metrics,
    )
    plot_summary_histograms(
        weight_stats,
        act_stats,
        cv_stats,
        args.out_dir / "06_summary_histograms.png",
        q_weight_stats=q_weight_stats,
        q_act_stats=q_act_stats,
        q_cv_stats=q_cv_stats,
    )
    print(f"Done. Plots and stats written to {args.out_dir}")


if __name__ == "__main__":
    main()
