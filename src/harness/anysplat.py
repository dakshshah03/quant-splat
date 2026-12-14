"""Build AnySplat and load its checkpoint.

AnySplat (https://github.com/Sage-PhysicalAI/AnySplat) keeps the Hydra layout
of MVSplat, but the generic loader in ``feedforward.py`` cannot build it:

* its ``ModelWrapper`` takes one ``model`` instead of an encoder and decoder,
* the released weights are the ``AnySplat`` module saved with
  ``PyTorchModelHubMixin`` (``model.safetensors``, keys ``encoder.*``), and
* ``EncoderAnySplat.__init__`` downloads facebook/VGGT-1B (5 GB) only to
  initialise weights that the AnySplat checkpoint then overwrites.

``load_anysplat`` returns the ``AnySplat`` module, whose children are
``encoder`` and ``decoder``, so quantization keys look like
``encoder.aggregator.global_blocks.0.attn.qkv``. It accepts the Hugging Face
``model.safetensors`` or a Lightning checkpoint from AnySplat's own training
(keys ``model.encoder.*``).

The model config comes from the checkout's Hydra experiment (``dl3dv``,
``co3d``, ``scannetpp``, ``multi-dataset``), which matches the released
``config.json``, with distillation forced off. With distillation on, the encoder
keeps a second copy of the VGGT aggregator and heads and runs it on every
forward pass.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

from torch import nn

from . import ModelLoadError, find_checkout
from .feedforward import (
    activate_checkout,
    compose_experiment,
    load_checkpoint,
    resolve_hydra_experiment,
)

MODEL_NAME = "anysplat"
_OVERRIDES = (
    "++model.encoder.distill=false",
    # main.yaml sets this to ${hydra.run.dir}, which compose() cannot resolve.
    "train.output_path=outputs",
)


def load_anysplat(weights: Path, experiment_name: str) -> nn.Module:
    """Build AnySplat for ``experiment_name`` and load ``weights``."""
    root = find_checkout(MODEL_NAME)
    if root is None:
        raise ModelLoadError(
            "AnySplat checkout not found at src/models/anysplat "
            "(it needs config/main.yaml and src/model/model_wrapper.py)."
        )
    root = root.resolve()
    if not weights.is_file():
        raise ModelLoadError(f"Weights file not found: {weights}")

    experiment = resolve_hydra_experiment(root, experiment_name)
    cfg = compose_experiment(root, experiment, _OVERRIDES)
    activate_checkout(root)
    model = _build(root, cfg)
    load_checkpoint(model, weights, strip_prefixes=("module.", "model."), assign=True)
    return model


def _build(root: Path, cfg) -> nn.Module:
    from dacite import Config, from_dict
    from omegaconf import OmegaConf

    from src.global_cfg import set_cfg
    from src.model.decoder.decoder_splatting_cuda import DecoderSplattingCUDACfg
    from src.model.encoder.anysplat import EncoderAnySplatCfg
    from src.model.model.anysplat import AnySplat

    set_cfg(cfg)
    try:
        dacite_cfg = Config(type_hooks={Path: Path})
        encoder_cfg = from_dict(
            EncoderAnySplatCfg,
            OmegaConf.to_container(cfg.model.encoder, resolve=True),
            config=dacite_cfg,
        )
        decoder_cfg = from_dict(
            DecoderSplattingCUDACfg,
            OmegaConf.to_container(cfg.model.decoder, resolve=True),
            config=dacite_cfg,
        )
        with _vggt_without_download():
            return AnySplat(encoder_cfg, decoder_cfg)
    except ModelLoadError:
        raise
    except Exception as exc:
        raise ModelLoadError(f"Could not build {root.name}: {exc}") from exc


@contextlib.contextmanager
def _vggt_without_download():
    """Make ``VGGT.from_pretrained`` build a randomly initialised VGGT.

    ``EncoderAnySplat`` keeps VGGT's aggregator, camera head, and depth head.
    Every one of those tensors is in the AnySplat checkpoint, and
    ``load_checkpoint`` requires all of them, so the downloaded VGGT-1B
    weights would only be overwritten. ``VGGT()`` defaults match VGGT-1B
    (img_size 518, patch_size 14, embed_dim 1024).
    """
    import src.model.encoder.anysplat as encoder_module

    original = encoder_module.VGGT

    class _LocalVGGT(original):
        @classmethod
        def from_pretrained(cls, *_args, **_kwargs):
            return original()

    encoder_module.VGGT = _LocalVGGT
    try:
        yield
    finally:
        encoder_module.VGGT = original
