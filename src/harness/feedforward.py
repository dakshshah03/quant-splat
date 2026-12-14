"""Build Hydra feed-forward 3DGS models and load their checkpoints.

MVSplat, pixelSplat, and DepthSplat share one layout: a Hydra config under
``config/``, and a Lightning ``ModelWrapper`` constructed from an encoder,
decoder, and losses. ``load_feedforward_model`` builds whichever checkout
``load_model`` points at. The experiment YAML decides which of that module's
children are quantized.
"""

from __future__ import annotations

import inspect
import pickle
import sys
from collections.abc import Mapping
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

from . import ModelLoadError, is_feedforward_checkout

_ACTIVE_ROOT: Path | None = None


def load_feedforward_model(
    root: Path,
    weights: Path,
    experiment_name: str,
) -> nn.Module:
    """Build the model in ``root`` for ``experiment_name`` and load ``weights``."""
    root = root.resolve()
    if not is_feedforward_checkout(root):
        raise ModelLoadError(
            f"{root} is not a feed-forward 3DGS checkout. Expected config/main.yaml "
            "and src/model/model_wrapper.py."
        )
    if not weights.is_file():
        raise ModelLoadError(f"Weights file not found: {weights}")

    experiment = resolve_hydra_experiment(root, experiment_name)
    cfg = compose_experiment(root, experiment)
    activate_checkout(root)
    model = build_model_wrapper(root, cfg)
    load_checkpoint(model, weights)
    return model


def resolve_hydra_experiment(root: Path, experiment_name: str) -> str:
    """Map an experiment name onto a file in ``config/experiment``.

    An exact stem wins. Otherwise the longest stem contained in
    ``experiment_name`` wins, so ``mvsplat_re10k_mixed_w8a8`` selects
    ``re10k``. Two unrelated stems in one name is an error.
    """
    experiment_dir = root / "config" / "experiment"
    if not experiment_dir.is_dir():
        raise ModelLoadError(f"No Hydra experiments at {experiment_dir}")

    stems = sorted(path.stem for path in experiment_dir.glob("*.yaml"))
    if experiment_name in stems:
        return experiment_name

    lowered = experiment_name.lower()
    matches = [stem for stem in stems if stem.lower() in lowered]
    if not matches:
        available = ", ".join(stems) if stems else "none"
        raise ModelLoadError(
            f"Experiment name {experiment_name!r} does not match a Hydra experiment "
            f"in {experiment_dir}. Available: {available}."
        )

    matches.sort(key=len, reverse=True)
    specific = [
        stem
        for stem in matches
        if not any(
            other != stem and stem.lower() in other.lower() for other in matches
        )
    ]
    if len(specific) != 1:
        raise ModelLoadError(
            f"Experiment name {experiment_name!r} matches more than one Hydra "
            f"experiment in {experiment_dir}: {', '.join(specific or matches)}."
        )
    return specific[0]


def compose_experiment(
    root: Path,
    experiment: str,
    overrides: tuple[str, ...] = (),
) -> DictConfig:
    """Compose ``config/main.yaml`` with ``+experiment=<experiment>``.

    ``overrides`` are extra Hydra overrides applied after the defaults below.
    """
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    config_dir = root / "config"
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
            cfg = compose(
                config_name="main",
                overrides=[
                    f"+experiment={experiment}",
                    "mode=test",
                    "wandb.mode=disabled",
                    *overrides,
                ],
            )
            # Keep a plain config after Hydra clears its global state.
            return OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    except Exception as exc:
        raise ModelLoadError(
            f"Could not compose the {experiment!r} experiment in {config_dir}: {exc}"
        ) from exc


def activate_checkout(root: Path) -> None:
    """Import ``src.*`` from ``root`` instead of another checkout.

    These repos all use the package name ``src``. Switching checkouts drops
    the previously imported ``src`` modules so the next import binds to
    ``root``.
    """
    global _ACTIVE_ROOT
    root = root.resolve()
    if not (root / "src" / "model").is_dir():
        raise ModelLoadError(f"Model package not found: {root / 'src' / 'model'}")

    if _ACTIVE_ROOT is not None and _ACTIVE_ROOT != root:
        _drop_imported_src()
    elif _imported_src_is_foreign(root):
        _drop_imported_src()

    root_str = str(root)
    if root_str in sys.path:
        sys.path.remove(root_str)
    sys.path.insert(0, root_str)
    _ACTIVE_ROOT = root


def build_model_wrapper(root: Path, cfg_dict: DictConfig) -> nn.Module:
    """Construct ``ModelWrapper`` from the checkout that is on ``sys.path``."""
    from src.config import load_typed_root_config
    from src.global_cfg import set_cfg
    from src.loss import get_losses
    from src.model.decoder import get_decoder
    from src.model.encoder import get_encoder
    from src.model.model_wrapper import ModelWrapper

    # Encoder construction reads this global. Set it on the checkout's copy.
    set_cfg(cfg_dict)

    try:
        cfg = load_typed_root_config(cfg_dict)
        encoder, _visualizer = get_encoder(cfg.model.encoder)
        provided = {
            "optimizer_cfg": cfg.optimizer,
            "test_cfg": cfg.test,
            "train_cfg": cfg.train,
            "encoder": encoder,
            "encoder_visualizer": None,
            "decoder": get_decoder(cfg.model.decoder, cfg.dataset),
            "losses": get_losses(cfg.loss),
            "step_tracker": None,
            "eval_data_cfg": None,
        }
        return _construct_wrapper(ModelWrapper, provided)
    except ModelLoadError:
        raise
    except Exception as exc:
        raise ModelLoadError(
            f"Could not build {root.name} from its ModelWrapper: {exc}"
        ) from exc


def load_checkpoint(
    model: nn.Module,
    weights: Path,
    strip_prefixes: tuple[str, ...] = ("module.",),
    *,
    assign: bool = False,
) -> nn.Module:
    """Load a state dict, Lightning checkpoint, or ``.safetensors`` file into ``model``.

    Each prefix in ``strip_prefixes`` is removed from the start of checkpoint
    keys, in order. Every key in ``model.state_dict()`` must be present with the
    same shape, and the checkpoint must not contain tensors the model does not
    have.
    """
    if not weights.is_file():
        raise ModelLoadError(f"Weights file not found: {weights}")
    try:
        if weights.suffix == ".safetensors":
            from safetensors.torch import load_file

            checkpoint = load_file(weights, device="cpu")
        else:
            checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, pickle.UnpicklingError) as exc:
        raise ModelLoadError(f"Could not read weights from {weights}: {exc}") from exc

    state = _checkpoint_tensors(checkpoint, weights)
    model_state = model.state_dict()
    incoming: dict[str, torch.Tensor] = {}
    unexpected: list[str] = []
    for key, value in state.items():
        if not isinstance(key, str):
            raise ModelLoadError(
                f"Checkpoint key {key!r} in {weights} is not a string"
            )
        name = key
        for prefix in strip_prefixes:
            name = name.removeprefix(prefix)
        if name not in model_state:
            unexpected.append(name)
            continue
        if model_state[name].shape != value.shape:
            raise ModelLoadError(
                f"Shape mismatch for {name}: checkpoint {tuple(value.shape)} "
                f"vs model {tuple(model_state[name].shape)} ({weights})"
            )
        incoming[name] = value

    missing = [name for name in model_state if name not in incoming]
    if missing or unexpected:
        raise ModelLoadError(
            f"Checkpoint {weights} does not match this model. "
            f"Missing {len(missing)} tensors ({_preview(missing)}). "
            f"Unexpected tensors: {len(unexpected)} ({_preview(unexpected)})."
        )
    model.load_state_dict(incoming, strict=True, assign=assign)
    return model


def _construct_wrapper(wrapper_cls: type[nn.Module], provided: Mapping[str, object]) -> nn.Module:
    signature = inspect.signature(wrapper_cls.__init__)
    kwargs = {}
    missing = []
    for name, param in signature.parameters.items():
        if name == "self" or param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if name in provided:
            kwargs[name] = provided[name]
            continue
        if param.default is inspect.Parameter.empty:
            missing.append(name)
    if missing:
        raise ModelLoadError(
            f"{wrapper_cls.__name__} needs arguments this loader does not supply: "
            f"{missing}. Register a custom loader with harness.register_model."
        )
    return wrapper_cls(**kwargs)


def _checkpoint_tensors(checkpoint: object, path: Path) -> Mapping[str, torch.Tensor]:
    state: object
    if isinstance(checkpoint, Mapping) and isinstance(checkpoint.get("state_dict"), Mapping):
        state = checkpoint["state_dict"]
    elif isinstance(checkpoint, Mapping) and isinstance(checkpoint.get("model"), Mapping):
        state = checkpoint["model"]
    else:
        state = checkpoint
    if not isinstance(state, Mapping) or not state:
        raise ModelLoadError(
            f"{path} is not a state dict or a Lightning checkpoint. "
            f"Got {type(checkpoint).__name__}."
        )
    tensors: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if not torch.is_tensor(value):
            raise ModelLoadError(
                f"Checkpoint entry {key!r} in {path} is {type(value).__name__}, not a tensor"
            )
        tensors[str(key)] = value
    return tensors


def _preview(names: list[str], limit: int = 6) -> str:
    if not names:
        return "none"
    head = ", ".join(names[:limit])
    if len(names) > limit:
        return f"{head}, ..."
    return head


def _drop_imported_src() -> None:
    for key in list(sys.modules):
        if key == "src" or key.startswith("src."):
            del sys.modules[key]


def _imported_src_is_foreign(root: Path) -> bool:
    loaded = sys.modules.get("src")
    if loaded is None:
        return False
    paths = [Path(path).resolve() for path in getattr(loaded, "__path__", [])]
    model_src = (root / "src").resolve()
    if not paths:
        return True
    return all(path != model_src and model_src not in path.parents for path in paths)
