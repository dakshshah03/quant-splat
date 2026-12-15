"""Tests for the nested quantization config tree (src/quant_tree.py).

    uv run --with pytest pytest tests
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import ConfigError, ExperimentConfig, load_config, parse_cost_volume_quantization, parse_quantization  # noqa: E402
from quant_tree import QuantTreeError, resolve  # noqa: E402
from quantize import QuantizeError, _quantize  # noqa: E402



class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.ModuleDict({"qkv": nn.Linear(8, 24), "proj": nn.Linear(8, 8)})
        self.norm = nn.LayerNorm(8)
        self.mlp = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 8))


class Toy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.blocks = nn.ModuleList(Block() for _ in range(12))
        self.encoder.conv = nn.Conv2d(3, 8, 3)
        self.encoder.head = nn.Linear(8, 4)
        self.decoder = nn.Module()


def assign(text: str) -> dict[str, str | None]:
    rules = parse_quantization(yaml.safe_load(text))
    resolution = resolve(rules, Toy())
    return {
        fqn: None if config is None else type(config).__name__
        for fqn, config in resolution.assignments.items()
    }


def test_subtree_config_reaches_every_linear():
    got = assign("""
encoder:
  blocks: {_type: Int8DynamicActivationInt8WeightConfig, _version: 2, _data: {}}
""")
    assert len(got) == 12 * 4
    assert set(got.values()) == {"Int8DynamicActivationInt8WeightConfig"}
    assert "encoder.blocks.0.norm" not in got and "encoder.head" not in got


def test_deeper_entry_wins_and_null_keeps_precision():
    got = assign("""
encoder:
  _config: &w8 {_type: Int8DynamicActivationInt8WeightConfig, _version: 2, _data: {}}
  blocks:
    3: null
    "*":
      mlp: {_type: Int4WeightOnlyConfig, _data: {group_size: 128}}
""")
    assert got["encoder.head"] == "Int8DynamicActivationInt8WeightConfig"
    assert got["encoder.blocks.0.attn.qkv"] == "Int8DynamicActivationInt8WeightConfig"
    assert got["encoder.blocks.0.mlp.0"] == "Int4WeightOnlyConfig"
    # blocks.*.mlp is deeper than blocks.3, so it wins inside block 3's MLP.
    assert got["encoder.blocks.3.attn.proj"] is None
    assert got["encoder.blocks.3.mlp.2"] == "Int4WeightOnlyConfig"


def test_name_beats_range_beats_wildcard_at_same_depth():
    got = assign("""
encoder:
  blocks:
    "*": {_type: Int8DynamicActivationInt8WeightConfig, _version: 2, _data: {}}
    "0-5": {_type: Int4WeightOnlyConfig, _data: {group_size: 128}}
    2: null
""")
    assert got["encoder.blocks.2.attn.qkv"] is None
    assert got["encoder.blocks.4.attn.qkv"] == "Int4WeightOnlyConfig"
    assert got["encoder.blocks.6.attn.qkv"] == "Int8DynamicActivationInt8WeightConfig"


def test_lists_and_dotted_keys():
    got = assign("""
encoder.blocks:
  "0,2,10-11":
    attn.qkv: {_type: Int8DynamicActivationInt8WeightConfig, _version: 2, _data: {}}
""")
    assert sorted(got) == [
        f"encoder.blocks.{i}.attn.qkv" for i in (0, 10, 11, 2)
    ]


def test_order_in_file_does_not_matter():
    a = assign("""
encoder:
  blocks: {_type: Int8DynamicActivationInt8WeightConfig, _version: 2, _data: {}}
  blocks.1: null
""")
    b = assign("""
encoder:
  blocks.1: null
  blocks: {_type: Int8DynamicActivationInt8WeightConfig, _version: 2, _data: {}}
""")
    assert a == b and a["encoder.blocks.1.mlp.0"] is None


def test_unknown_module_lists_the_children():
    with pytest.raises(QuantTreeError, match=r"'atn' is not a child of encoder\.blocks\.\*.*attn, mlp, norm"):
        assign("encoder: {blocks: {'*': {atn: null}}}")


def test_config_that_covers_no_linear_is_an_error():
    with pytest.raises(QuantTreeError, match="applies to no Linear"):
        assign("""
encoder:
  conv: {_type: Int8DynamicActivationInt8WeightConfig, _version: 2, _data: {}}
""")
    with pytest.raises(QuantTreeError, match="applies to no Linear"):
        assign("""
encoder:
  blocks.0: {_type: Int8DynamicActivationInt8WeightConfig, _version: 2, _data: {}}
  blocks.0.attn: null
  blocks.0.mlp: null
""")


def test_equally_specific_conflict_is_an_error():
    with pytest.raises(QuantTreeError, match="equally specifically"):
        assign("""
encoder:
  blocks:
    "0-5": null
    "3-8": {_type: Int8DynamicActivationInt8WeightConfig, _version: 2, _data: {}}
""")


@pytest.mark.parametrize(
    "text, message",
    [
        ("encoder: {blocks: {}}", "empty mapping"),
        ("encoder: {blocks: 3}", "expected child modules"),
        ("encoder: {_data: {}}", "without _type"),
        ("encoder: {_extra: null}", "unknown reserved key"),
        ("encoder: {'blo*': null}", "partial globs"),
        ("encoder: {blocks: {'5-2': null}}", "empty"),
        ("encoder: {yes: null}", "boolean"),
        ("encoder: {_config: {blocks: null}}", "not child modules"),
    ],
)
def test_malformed_trees(text, message):
    with pytest.raises(ConfigError, match=message):
        parse_quantization(yaml.safe_load(text))


def test_same_path_twice_is_an_error():
    with pytest.raises(ConfigError, match="more than once"):
        parse_quantization(yaml.safe_load("encoder: {blocks.0: null, blocks: {0: null}}"))


def test_old_flat_format_is_rejected_with_a_hint():
    with pytest.raises(ConfigError, match="old flat format"):
        parse_quantization({"re:encoder\\..+": None})


def test_fqn_config_lists_exact_linear_names():
    rules = parse_quantization(yaml.safe_load("""
encoder:
  blocks:
    0: {_type: Int8DynamicActivationInt8WeightConfig, _version: 2, _data: {}}
    1: null
"""))
    resolution = resolve(rules, Toy())
    fqn_config = resolution.fqn_config()
    assert list(fqn_config.fqn_to_config) == [
        "encoder.blocks.0.attn.qkv",
        "encoder.blocks.0.attn.proj",
        "encoder.blocks.0.mlp.0",
        "encoder.blocks.0.mlp.2",
    ]
    assert len(resolution.unassigned) == 12 * 4 + 1 - 8


def test_repo_configs_parse():
    configs_dir = Path(__file__).resolve().parents[1] / "configs"
    loaded = {path.name: load_config(path) for path in sorted(configs_dir.glob("*.yaml"))}
    assert {"anysplat.yaml", "depthsplat.yaml", "depthsplat_large.yaml", "mvsplat.yaml"} <= set(loaded)
    assert loaded["depthsplat.yaml"].cost_volume_quantization == "int8"
    assert loaded["depthsplat_large.yaml"].cost_volume_quantization == "bf16"
    assert loaded["mvsplat.yaml"].cost_volume_quantization is None
    assert loaded["anysplat.yaml"].cost_volume_quantization is None


def test_cost_volume_quantization_parsing():
    assert parse_cost_volume_quantization(None) is None
    assert parse_cost_volume_quantization("INT8") == "int8"
    assert parse_cost_volume_quantization("bf16") == "bf16"
    assert parse_cost_volume_quantization("fp8") == "fp8"
    with pytest.raises(ConfigError, match="cost_volume_quantization"):
        parse_cost_volume_quantization("int4")


def test_quantize_applies_nested_config_and_cost_volume():
    model = Toy()
    model.encoder.depth_predictor = nn.Module()
    model.encoder.depth_predictor.cost_volume_quant = None
    rules = parse_quantization(yaml.safe_load("""
encoder:
  blocks.0.attn: {_type: Int8DynamicActivationInt8WeightConfig, _version: 2, _data: {}}
"""))
    cfg = ExperimentConfig("mvsplat", "test_exp", rules, cost_volume_quantization="int8")
    _quantize(model, cfg, device=None)
    assert model.encoder.depth_predictor.cost_volume_quant == "int8"
    assert type(model.encoder.blocks[0].attn["qkv"].weight) is not type(model.encoder.blocks[1].attn["qkv"].weight)

    bad_model = Toy()
    with pytest.raises(QuantizeError, match="cost_volume_quantization"):
        _quantize(bad_model, cfg, device=None)
