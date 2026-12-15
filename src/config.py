"""Read an experiment YAML into a torchao quantization config.

The ``quantization`` mapping is a tree that mirrors the model's modules; see
``quant_tree`` for the full syntax. Its leaves are ``null`` (full precision)
or a document that ``torchao.core.config.config_from_dict`` accepts:

.. code-block:: yaml

   quantization:
     encoder:
       backbone:
         transformer:
           _type: Int8DynamicActivationInt8WeightConfig
           _version: 2
           _data: {}

A config applies to every ``nn.Linear`` under its node, and the most specific
entry wins. ``ExperimentConfig.fqn_config(model)`` resolves the tree against a
model into an exact-FQN ``torchao.quantization.FqnToConfig`` for ``quantize_``.

    python src/config.py configs/mvsplat.yaml                 # parse and list entries
    python src/config.py configs/mvsplat.yaml --weights CKPT  # also resolve against the model
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml
from torch import nn
from torchao.core.config import ALLOWED_AO_MODULES, AOBaseConfig, config_from_dict
from torchao.quantization import FqnToConfig

from quant_tree import QuantTreeError, Resolution, Rule, parse_tree, resolve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "mvsplat.yaml"

_REQUIRED_FIELDS = ("model_name", "experiment_name", "quantization")
_OPTIONAL_FIELDS = ("cost_volume_quantization",)
_FIELDS = _REQUIRED_FIELDS + _OPTIONAL_FIELDS
_COST_VOLUME_MODES = ("fp32", "fp16", "bf16", "int8", "fp8")


class ConfigError(ValueError):
    """The experiment YAML is missing a field or is not a torchao config."""


@dataclass(frozen=True)
class ExperimentConfig:
    model_name: str
    experiment_name: str
    quantization: tuple[Rule, ...]
    cost_volume_quantization: str | None = None

    def resolve(self, model: nn.Module) -> Resolution:
        """Map each ``nn.Linear`` in ``model`` to the config of its most specific entry."""
        try:
            return resolve(self.quantization, model)
        except QuantTreeError as exc:
            raise ConfigError(f"{self.experiment_name}: {exc}") from exc

    def fqn_config(self, model: nn.Module) -> FqnToConfig:
        """Build the ``FqnToConfig`` passed to ``quantize_(model, ..., filter_fn=None)``."""
        return self.resolve(model).fqn_config()


def load_config(path: str | Path | None = None) -> ExperimentConfig:
    """Read an experiment YAML from ``path`` or ``configs/mvsplat.yaml``."""
    config_path = DEFAULT_CONFIG_PATH if path is None else Path(path)
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")

    try:
        raw = yaml.safe_load(config_path.read_text())
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError(f"{config_path} must contain a YAML mapping")

    unknown = sorted(set(raw) - set(_FIELDS))
    if unknown:
        raise ConfigError(
            f"Unknown config fields {unknown} in {config_path}; expected {list(_FIELDS)}"
        )
    missing = [name for name in _REQUIRED_FIELDS if name not in raw]
    if missing:
        raise ConfigError(f"Missing config fields {missing} in {config_path}")

    return ExperimentConfig(
        model_name=_require_name(raw["model_name"], "model_name"),
        experiment_name=_require_name(raw["experiment_name"], "experiment_name"),
        quantization=parse_quantization(raw["quantization"]),
        cost_volume_quantization=parse_cost_volume_quantization(
            raw.get("cost_volume_quantization")
        ),
    )


def parse_cost_volume_quantization(raw: Any) -> str | None:
    """Validate optional ``cost_volume_quantization`` mode (fp32, fp16, bf16, int8, fp8, or null)."""
    if raw is None:
        return None
    if not isinstance(raw, str) or raw.lower() not in _COST_VOLUME_MODES:
        allowed = ", ".join(_COST_VOLUME_MODES)
        raise ConfigError(
            f"cost_volume_quantization must be one of ({allowed}) or null, got {raw!r}"
        )
    return raw.lower()


def parse_quantization(raw: Any) -> tuple[Rule, ...]:
    """Turn a nested YAML quantization mapping into rules (see ``quant_tree``).

    Config documents are decoded with ``config_from_dict``; ``null`` stays
    ``None``. Paths are checked against a model later, in ``resolve``.
    """
    if raw is not None and not isinstance(raw, Mapping):
        raise ConfigError(
            "quantization must be a mapping that mirrors the model's modules"
        )
    if isinstance(raw, Mapping):
        regex_keys = [key for key in raw if isinstance(key, str) and key.startswith("re:")]
        if regex_keys or "_default" in raw:
            raise ConfigError(
                "quantization uses the old flat format (re: keys / _default). Write it "
                "as nested module names; see src/quant_tree.py."
            )
    try:
        return parse_tree(raw, _parse_ao_config)
    except QuantTreeError as exc:
        raise ConfigError(str(exc)) from exc


def _require_name(value: Any, field: str) -> str:
    if not isinstance(value, str) or value.strip() == "":
        raise ConfigError(f"{field} must be a non-empty string, got {value!r}")
    return value


def _parse_ao_config(fqn: str, value: Any) -> AOBaseConfig:
    if not isinstance(value, Mapping):
        raise ConfigError(
            f"Quantization config for {fqn!r} must be a mapping with _type and _data, "
            f"or null to keep full precision. Got {type(value).__name__}."
        )

    payload = dict(value)
    type_name = payload.get("_type")
    data = payload.get("_data", {})
    if not isinstance(type_name, str) or type_name == "":
        raise ConfigError(
            f"Quantization config for {fqn!r} is missing a string _type. "
            "Use a torchao config name such as Int8DynamicActivationInt8WeightConfig."
        )
    if not isinstance(data, dict):
        raise ConfigError(f"_data for {fqn!r} must be a mapping")

    document: dict[str, Any] = {"_type": type_name, "_data": data}
    if "_version" in payload:
        version = payload["_version"]
        if not isinstance(version, int):
            raise ConfigError(f"_version for {fqn!r} must be an integer")
        document["_version"] = version
    else:
        document["_version"] = _config_version(type_name)

    extra = sorted(set(payload) - {"_type", "_version", "_data"})
    if extra:
        raise ConfigError(
            f"Quantization config for {fqn!r} has unknown fields {extra}; "
            "torchao documents use _type, _version, and _data"
        )

    try:
        config = config_from_dict(document)
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            f"Could not build a torchao config for {fqn!r} from {type_name}: {exc}"
        ) from exc

    if not isinstance(config, AOBaseConfig):
        raise ConfigError(
            f"Quantization entry {fqn!r} decoded to {type(config).__name__}, "
            "which is not a torchao AOBaseConfig"
        )
    return config


def _config_version(type_name: str) -> int:
    cls = _resolve_ao_class(type_name)
    if dataclasses.is_dataclass(cls):
        for field in dataclasses.fields(cls):
            if field.name == "version" and field.default is not dataclasses.MISSING:
                return int(field.default)
    version = getattr(cls, "version", 1)
    if isinstance(version, int):
        return version
    return 1


def _resolve_ao_class(type_name: str) -> type:
    for module_path in ALLOWED_AO_MODULES:
        try:
            module = importlib.import_module(module_path)
        except ImportError:
            continue
        cls = getattr(module, type_name, None)
        if isinstance(cls, type):
            return cls
    allowed = ", ".join(sorted(ALLOWED_AO_MODULES))
    raise ConfigError(
        f"Unknown torchao config {type_name!r}. "
        f"It was not found in: {allowed}"
    )


def _label(config: AOBaseConfig | None) -> str:
    return "full precision" if config is None else type(config).__name__


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Parse an experiment YAML and list its entries.")
    parser.add_argument("config", nargs="?", type=Path, help="defaults to configs/mvsplat.yaml")
    parser.add_argument(
        "--weights",
        type=Path,
        help="also build the model (on CPU), resolve the tree against it, and show "
        "which nn.Linear modules each entry decides",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    print(f"{cfg.model_name} / {cfg.experiment_name}")
    if cfg.cost_volume_quantization is not None:
        print(f"  cost_volume_quantization: {cfg.cost_volume_quantization}")
    width = max((len(rule.key) for rule in cfg.quantization), default=0)
    for rule in cfg.quantization:
        print(f"  {rule.key:{width}}  {_label(rule.config)}")
    if args.weights is None:
        return

    from harness import load_model

    model = load_model(cfg.model_name, args.weights, cfg.experiment_name)
    resolution = cfg.resolve(model)
    print("\nnn.Linear modules decided by each entry:")
    for rule in cfg.quantization:
        fqns = resolution.winners.get(rule.key, [])
        print(f"  {rule.key:{width}}  {len(fqns):5d}  {_label(rule.config)}")
    print(f"  {'(no entry: unchanged)':{width}}  {len(resolution.unassigned):5d}")


if __name__ == "__main__":
    main()
