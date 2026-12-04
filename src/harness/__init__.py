"""Load the feed-forward 3DGS model named by an experiment config.

``quantize_model`` calls ``load_model``. The model is chosen by
``model_name``:

* a checkout under ``src/models/<model_name>`` with the Hydra layout used by
  MVSplat, pixelSplat, and DepthSplat (``config/main.yaml`` and
  ``src/model/model_wrapper.py``)
* or a loader registered with ``register_model`` for an architecture that
  does not use that layout

Quantization is not applied here. The returned module only has to use the
same module names as the experiment YAML.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from torch import nn

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

# Directory names that do not match ``model_name`` exactly.
_FOLDER_ALIASES: dict[str, tuple[str, ...]] = {
    "pixelsplat": ("pixel-splat", "pixel_splat"),
    "depthsplat": ("depth-splat", "depth_splat"),
    "pansplat": ("pan-splat", "pan_splat"),
}

ModelLoader = Callable[[Path, str], nn.Module]
_LOADERS: dict[str, ModelLoader] = {}


class ModelLoadError(ValueError):
    """The named model could not be built, or the checkpoint does not match it."""


def register_model(name: str, loader: ModelLoader) -> None:
    """Register ``loader`` for experiment configs whose ``model_name`` is ``name``.

    ``loader(weights, experiment_name)`` returns the module to quantize.
    A registered loader takes priority over a checkout in ``src/models``.
    """
    key = name.strip().lower()
    if key == "":
        raise ModelLoadError("model name must be a non-empty string")
    _LOADERS[key] = loader


def available_models() -> list[str]:
    """Model names that can be loaded right now."""
    names = set(_LOADERS)
    names.update(path.name.lower() for path in iter_checkouts())
    return sorted(names)


def load_model(model_name: str, weights: str | Path, experiment_name: str) -> nn.Module:
    """Build ``model_name`` and load ``weights``."""
    key = model_name.strip().lower()
    if key == "":
        raise ModelLoadError("model_name must be a non-empty string")

    loader = _LOADERS.get(key)
    if loader is not None:
        return loader(Path(weights), experiment_name)

    root = find_checkout(key)
    if root is None:
        raise ModelLoadError(_missing_model_message(key))

    from .feedforward import load_feedforward_model

    return load_feedforward_model(root, Path(weights), experiment_name)


def find_checkout(model_name: str) -> Path | None:
    """Return the checkout directory for ``model_name``, if one is present."""
    if not MODELS_DIR.is_dir():
        return None
    wanted = {model_name, *_FOLDER_ALIASES.get(model_name, ())}
    matches = [
        path
        for path in iter_checkouts()
        if path.name.lower() in wanted
    ]
    if len(matches) > 1:
        found = ", ".join(str(path) for path in matches)
        raise ModelLoadError(
            f"More than one checkout matches model {model_name!r}: {found}"
        )
    if len(matches) == 1:
        return matches[0]
    return None


def iter_checkouts():
    """Yield feed-forward checkouts under ``src/models``."""
    if not MODELS_DIR.is_dir():
        return
    for path in sorted(MODELS_DIR.iterdir()):
        if path.is_dir() and is_feedforward_checkout(path):
            yield path


def is_feedforward_checkout(root: Path) -> bool:
    """True when ``root`` looks like an MVSplat / pixelSplat / DepthSplat repo."""
    return (root / "config" / "main.yaml").is_file() and (
        root / "src" / "model" / "model_wrapper.py"
    ).is_file()


def _load_anysplat(weights: Path, experiment_name: str) -> nn.Module:
    from .anysplat import load_anysplat

    return load_anysplat(weights, experiment_name)


# AnySplat has the Hydra layout but not MVSplat's ModelWrapper signature.
register_model("anysplat", _load_anysplat)


def _missing_model_message(model_name: str) -> str:
    discovered = [path.name for path in iter_checkouts()]
    registered = sorted(_LOADERS)
    checkout = MODELS_DIR / model_name
    return (
        f"No loader for model {model_name!r}. "
        f"Checkouts in {MODELS_DIR}: {discovered or 'none'}. "
        f"Registered loaders: {registered or 'none'}. "
        f"Clone a feed-forward 3DGS repo such as MVSplat, pixelSplat, or DepthSplat "
        f"to {checkout} (it needs config/main.yaml and src/model/model_wrapper.py), "
        f"or register one with harness.register_model({model_name!r}, loader)."
    )
