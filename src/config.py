"""Read an experiment YAML into a torchao quantization config.

The ``quantization`` mapping is an ordered FQN table. Each value is either
``null`` (leave the module in full precision) or a document that
``torchao.core.config.config_from_dict`` accepts:

.. code-block:: yaml

   encoder.backbone.transformer.layers.0.self_attn.q_proj:
     _type: Int8DynamicActivationInt8WeightConfig
     _version: 2
     _data: {}

Keys are exact module or parameter names, ``_default``, or a Python regex
prefixed with ``re:`` (matched with ``re.fullmatch``). Order is precedence:
torchao applies the first match. ``ExperimentConfig.fqn_config`` wraps the
parsed table in ``torchao.quantization.FqnToConfig`` for ``quantize_``.
"""

from __future__ import annotations

import dataclasses
import importlib
import re
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml
from torchao.core.config import ALLOWED_AO_MODULES, AOBaseConfig, config_from_dict
from torchao.quantization import FqnToConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "mvsplat.yaml"

_REQUIRED_FIELDS = ("model_name", "experiment_name", "quantization")
_OPTIONAL_FIELDS = ("cost_volume_quantization",)
_FIELDS = _REQUIRED_FIELDS + _OPTIONAL_FIELDS
_COST_VOLUME_MODES = ("fp16", "bf16", "int8")


class ConfigError(ValueError):
    """The experiment YAML is missing a field or is not a torchao config."""


@dataclass(frozen=True)
class ExperimentConfig:
    model_name: str
    experiment_name: str
    quantization: OrderedDict[str, AOBaseConfig | None]
    cost_volume_quantization: str | None = None

    def fqn_config(self) -> FqnToConfig:
        """Build the ``FqnToConfig`` passed to ``quantize_(..., filter_fn=None)``."""
        return FqnToConfig(OrderedDict(self.quantization))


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
    """Validate optional ``cost_volume_quantization`` mode (fp16, bf16, int8, or null)."""
    if raw is None:
        return None
    if not isinstance(raw, str) or raw.lower() not in _COST_VOLUME_MODES:
        allowed = ", ".join(_COST_VOLUME_MODES)
        raise ConfigError(
            f"cost_volume_quantization must be one of ({allowed}) or null, got {raw!r}"
        )
    return raw.lower()


def parse_quantization(raw: Any) -> OrderedDict[str, AOBaseConfig | None]:
    """Turn a YAML quantization mapping into torchao configs.

    ``None`` values stay ``None`` so ``FqnToConfig`` skips those modules.
    Mapping values are decoded with ``config_from_dict``.
    """
    if raw is None:
        return OrderedDict()
    if not isinstance(raw, dict):
        raise ConfigError(
            "quantization must be a mapping of module FQN to a torchao config or null"
        )

    parsed: OrderedDict[str, AOBaseConfig | None] = OrderedDict()
    for key, value in raw.items():
        if not isinstance(key, str) or key == "":
            raise ConfigError(
                f"Quantization key must be a non-empty string, got {key!r}"
            )
        if key.startswith("re:"):
            _compile_fqn_pattern(key)
        parsed[key] = None if value is None else _parse_ao_config(key, value)
    return parsed


def _require_name(value: Any, field: str) -> str:
    if not isinstance(value, str) or value.strip() == "":
        raise ConfigError(f"{field} must be a non-empty string, got {value!r}")
    return value


def _compile_fqn_pattern(key: str) -> None:
    pattern = key.removeprefix("re:")
    try:
        re.compile(pattern)
    except re.error as exc:
        raise ConfigError(f"Invalid quantization regex {key!r}: {exc}") from exc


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


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    cfg = load_config(args[0] if args else None)
    print(f"{cfg.model_name} / {cfg.experiment_name}")
    if cfg.cost_volume_quantization is not None:
        print(f"  cost_volume_quantization: {cfg.cost_volume_quantization}")
    for key, value in cfg.quantization.items():
        label = "fp32" if value is None else type(value).__name__
        print(f"  {key}: {label}")


if __name__ == "__main__":
    main()
