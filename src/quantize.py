"""Quantize a feed-forward 3DGS checkpoint from an experiment config.

``quantize_model`` takes the experiment config (or a path to its YAML) and a
path to pretrained weights. It loads the model named by ``model_name``,
applies that config's torchao ``FqnToConfig``, and returns the quantized
module. The same call works for any model the harness can build: a checkout
of MVSplat, pixelSplat, DepthSplat, or another feed-forward model under
``src/models/<model_name>``, or a loader registered with
``harness.register_model``. Which modules are quantized comes only from the
YAML.

``quantize_`` runs in place; the returned object is the same module.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchao.quantization import quantize_

from config import ExperimentConfig, load_config
from harness import ModelLoadError, load_model

__all__ = ["QuantizeError", "quantize_model"]


class QuantizeError(ValueError):
    """The config or weights path cannot be quantized."""


def quantize_model(
    config: ExperimentConfig | str | Path,
    weights: str | Path,
    *,
    device: str | torch.device | None = None,
) -> nn.Module:
    """Load ``weights`` and quantize the model described by ``config``.

    ``config`` is an ``ExperimentConfig`` from ``config.load_config``, or a
    path to an experiment YAML. ``config.model_name`` selects the architecture.
    The quantization tree is resolved against the loaded model; a path that
    names no module raises ``config.ConfigError``.
    ``weights`` is a ``torch.save`` state dict or a Lightning checkpoint
    (``state_dict`` or ``model`` key). Each ``nn.Linear`` takes the config of
    the most specific quantization entry above it; a null entry leaves it in
    full precision, and Linears under no entry are unchanged.

    Args:
        config: Experiment config object or path to its YAML file.
        weights: Path to the pretrained checkpoint.
        device: Device used while quantizing. When set, the returned model
            lives on this device. When omitted, weights stay on CPU.

    Returns:
        The loaded module after ``quantize_``.
    """
    experiment = _resolve_config(config)
    weights_path = Path(weights).expanduser()
    if not weights_path.is_file():
        raise QuantizeError(f"Weights file not found: {weights_path}")

    try:
        model = load_model(
            experiment.model_name,
            weights_path,
            experiment.experiment_name,
        )
    except ModelLoadError as exc:
        raise QuantizeError(str(exc)) from exc

    return _quantize(model, experiment, device)


def _resolve_config(config: ExperimentConfig | str | Path) -> ExperimentConfig:
    if isinstance(config, ExperimentConfig):
        return config
    if isinstance(config, (str, Path)):
        return load_config(config)
    raise QuantizeError(
        "config must be an ExperimentConfig or a path to an experiment YAML, "
        f"got {type(config).__name__}"
    )


def _quantize(
    model: nn.Module,
    experiment: ExperimentConfig,
    device: str | torch.device | None,
) -> nn.Module:
    model.eval()
    if device is not None:
        model.to(device)
    quantize_(model, experiment.fqn_config(model), filter_fn=None, device=device)
    if experiment.cost_volume_quantization is not None:
        depth_predictor = getattr(getattr(model, "encoder", None), "depth_predictor", None)
        if depth_predictor is None or not hasattr(depth_predictor, "cost_volume_quant"):
            raise QuantizeError(
                f"Model {experiment.model_name!r} does not support cost_volume_quantization"
            )
        depth_predictor.cost_volume_quant = experiment.cost_volume_quantization
    return model
