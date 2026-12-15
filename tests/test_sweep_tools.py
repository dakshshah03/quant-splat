"""CPU tests for precision.py, memory.py, tools/sweep.py and tools/outliers.py.

    uv run --with pytest pytest tests/test_sweep_tools.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from memory import _called_modules, _disjoint_groups  # noqa: E402
from outliers import LayerStats, Thresholds, as_matrix, detect  # noqa: E402
from precision import (  # noqa: E402
    FakeFp8Linear,
    apply_precision,
    linear_fqns,
    module_weight_bytes,
    resolve_fp8_mode,
)
from sweep import (  # noqa: E402
    ALL,
    ALL_LINEAR,
    COST_VOLUME,
    COST_VOLUME_UNCHUNKED,
    FP32_REPEAT,
    cost_volume_module,
    discover_targets,
    expand_target,
    write_summary,
)


# --------------------------------------------------------------------------- toy model


class Block(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Block(), Block()])


class DepthPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Conv2d(3, 8, 3)
        self.transformer = Transformer()
        self.cost_volume_quant = None


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.depth_predictor = DepthPredictor()
        self.head = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 4))
        self.norm_only = nn.LayerNorm(4)


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()


def all_linears(model):
    return sorted(n for n, m in model.named_modules() if isinstance(m, nn.Linear))


# --------------------------------------------------------------------------- targets


def test_discover_targets_depth3_covers_each_linear_once():
    model = Toy()
    targets = discover_targets(model, depth=3)
    assert targets == [
        "encoder.depth_predictor.transformer",
        "encoder.head.0",
        "encoder.head.2",
    ]
    covered = sorted(f for t in targets for f in linear_fqns(model, t))
    assert covered == all_linears(model)


def test_discover_targets_depth2_and_per_layer():
    model = Toy()
    assert discover_targets(model, depth=2) == ["encoder.depth_predictor", "encoder.head"]
    per_layer = discover_targets(model, depth=5)
    assert per_layer[:2] == [
        "encoder.depth_predictor.transformer.layers.0",
        "encoder.depth_predictor.transformer.layers.1",
    ]
    deep = discover_targets(model, depth=6)
    assert "encoder.depth_predictor.transformer.layers.0.qkv" in deep
    assert sorted(deep) == all_linears(model)


def test_expand_target_and_cost_volume():
    model = Toy()
    targets = discover_targets(model, depth=3)
    assert cost_volume_module(model) == "encoder.depth_predictor"
    assert expand_target(model, COST_VOLUME, targets) == ([], True)
    assert expand_target(model, COST_VOLUME_UNCHUNKED, targets) == ([], True)
    assert expand_target(model, FP32_REPEAT, targets) == ([], False)
    fqns, cv = expand_target(model, ALL_LINEAR, targets)
    assert sorted(fqns) == all_linears(model) and cv is False
    assert expand_target(model, ALL, targets)[1] is True
    assert expand_target(model, "encoder.head", targets) == (["encoder.head.0", "encoder.head.2"], False)


# --------------------------------------------------------------------------- precision


def test_fp16_keeps_io_dtype_and_halves_weights():
    torch.manual_seed(0)
    model = Toy()
    x = torch.randn(5, 16)
    ref = model.encoder.head(x)
    before = module_weight_bytes(model.encoder.head)
    applied = apply_precision(model, linear_fqns(model, "encoder.head"), "fp16")
    out = model.encoder.head(x)
    assert applied == "fp16"
    assert out.dtype == torch.float32
    assert model.encoder.head[0].weight.dtype == torch.float16
    assert module_weight_bytes(model.encoder.head) == before // 2
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
    # untouched modules stay fp32
    assert model.encoder.depth_predictor.transformer.layers[0].qkv.weight.dtype == torch.float32


def test_fp8_sim_rounds_but_stays_close():
    torch.manual_seed(0)
    model = Toy()
    x = torch.randn(7, 16)
    ref = model.encoder.head(x)
    applied = apply_precision(model, linear_fqns(model, "encoder.head"), "fp8", fp8_mode="sim")
    assert applied == "fp8_sim"
    assert isinstance(model.encoder.head[0], FakeFp8Linear)
    out = model.encoder.head(x)
    assert not torch.equal(out, ref)
    assert (out - ref).abs().max() < 0.1 * ref.abs().max()
    # every weight row is exactly representable in e4m3 after its row scale
    w = model.encoder.head[0].weight
    scale = w.abs().amax(1, keepdim=True) / torch.finfo(torch.float8_e4m3fn).max
    torch.testing.assert_close((w / scale).to(torch.float8_e4m3fn).float() * scale, w)


def test_fp8_auto_falls_back_without_fp8_gpu():
    if torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9):
        pytest.skip("this GPU has native fp8")
    assert resolve_fp8_mode("auto") == "fp8_sim"
    with pytest.raises(RuntimeError):
        resolve_fp8_mode("native")


def test_apply_precision_rejects_non_linear():
    with pytest.raises(ValueError):
        apply_precision(Toy(), ["encoder.depth_predictor.cnn"], "fp16")


def test_int8_shrinks_weight_bytes():
    model = Toy()
    fqns = linear_fqns(model, "encoder.depth_predictor.transformer")
    before = module_weight_bytes(model.encoder.depth_predictor.transformer)
    try:
        apply_precision(model, fqns, "int8")
    except Exception as exc:  # torchao kernels can be unavailable on some CPUs
        pytest.skip(f"torchao int8 unavailable here: {exc}")
    after = module_weight_bytes(model.encoder.depth_predictor.transformer)
    assert after < before * 0.5


# --------------------------------------------------------------------------- memory


def test_disjoint_groups_split_nested_modules():
    groups = _disjoint_groups(["encoder", "encoder.head", "encoder.depth_predictor", "encoder.head.0"])
    for group in groups:
        for a in group:
            for b in group:
                assert a == b or not (a.startswith(b + ".") or b.startswith(a + "."))
    assert sorted(sum(groups, [])) == sorted(["encoder", "encoder.head", "encoder.depth_predictor", "encoder.head.0"])


# --------------------------------------------------------------------------- outliers


def test_detect_massive_activation():
    a = torch.randn(1000, 64) * 0.1
    a[10, 3] = 500.0
    a[20, 5] = -400.0
    r = detect(a, Thresholds())
    assert set(map(tuple, r["massive_mask"].nonzero().tolist())) == {(10, 3), (20, 5)}
    signed = detect(a, Thresholds(signed=True))
    assert set(map(tuple, signed["massive_mask"].nonzero().tolist())) == {(10, 3)}


def test_massive_needs_both_conditions():
    # Large relative to the mean, but below gamma: not massive.
    a = torch.full((100, 100), 1e-3)
    a[0, 0] = 10.0
    assert not detect(a, Thresholds())["massive_mask"].any()


def test_detect_channelwise_outlier():
    torch.manual_seed(0)
    a = torch.randn(2000, 32)
    a[:, 7] = 12.0 + 0.1 * torch.randn(2000)  # large, steady channel
    a[:, 9] = 12.0 + 3.0 * torch.randn(2000)  # large but noisy: std too high
    r = detect(a, Thresholds())
    assert r["channel_mask"].nonzero().flatten().tolist() == [7]


def test_as_matrix_conv_and_linear():
    x = torch.arange(2 * 3 * 4 * 5).float().reshape(2, 3, 4, 5)
    m = as_matrix(x, conv=True)
    assert m.shape == (2 * 4 * 5, 3)
    assert torch.equal(m[:, 1], x[:, 1].reshape(-1))
    assert as_matrix(torch.zeros(2, 7, 16), conv=False).shape == (14, 16)


def test_layer_stats_aggregates_calls():
    stats = LayerStats(kind="linear")
    th = Thresholds()
    for _ in range(4):
        a = torch.randn(20000, 16) * 0.1
        a[:, 2] = 20.0  # steady channel: clears 3*std(A) + mean|A| (~17 here)
        a[3, 5] = 1000.0  # clears 300 * mean|A| (~400) and gamma
        stats.update(a, th, top_k=3)
    s = stats.summary(min_call_fraction=0.5)
    assert s["calls"] == 4
    assert s["massive_count"] == 4 and s["calls_with_massive"] == 4
    assert list(s["massive_channels"]) == [5]
    assert s["outlier_channels"] == [2]
    assert len(s["top_massive"]) == 3


# --------------------------------------------------------------------------- summary


def test_write_summary(tmp_path):
    base = {
        "model": "toy", "summary": {"psnr": 30.0, "lpips": 0.1, "jod": 9.0, "encode_ms": 10.0,
                                    "render_ms": 2.0, "peak_vram_mb": 1000.0},
        "module_memory": {"encoder.head": {"weights_mib": 4.0, "activation_peak_mib": 2.0}},
    }
    run = {
        "model": "toy", "target": "encoder.head", "precision": "int8", "applied_precision": "int8",
        "linears_quantized": 2,
        "summary": {"psnr": 29.5, "lpips": 0.12, "jod": 8.9, "encode_ms": 9.0, "render_ms": 2.0,
                    "peak_vram_mb": 990.0},
        "quant_vs_fp32": {"jod": 9.8, "jod_loss": 0.2, "psnr": 40.0, "lpips": 0.01},
        "module_memory": {"encoder.head": {"weights_mib": 1.0, "activation_peak_mib": 2.5}},
    }
    (tmp_path / "fp32.json").write_text(json.dumps(base))
    (tmp_path / "encoder.head__int8.json").write_text(json.dumps(run))
    (tmp_path / "cost_volume__fp8.json").write_text(json.dumps(
        {"model": "toy", "target": "cost_volume", "precision": "fp8", "error": "Traceback\nBoom"}))
    rows = (write_summary(tmp_path)).read_text().splitlines()
    assert rows[0].startswith("model,target,precision")
    assert rows[1].startswith("toy,-,fp32")
    assert any(r.startswith("toy,cost_volume,fp8") and r.endswith("Boom") for r in rows)
    head = next(r for r in rows if r.startswith("toy,encoder.head,int8")).split(",")
    header = rows[0].split(",")
    row = dict(zip(header, head))
    assert float(row["d_psnr"]) == pytest.approx(-0.5)
    assert float(row["target_weights_mib"]) == 1.0
    assert float(row["target_weights_mib_fp32"]) == 4.0


def test_config_accepts_fp8_cost_volume():
    from config import parse_cost_volume_quantization

    assert parse_cost_volume_quantization("FP8") == "fp8"


def test_called_modules_expands_containers():
    model = Toy()
    layers = model.encoder.depth_predictor.transformer.layers
    assert _called_modules(layers) == list(layers)
    assert _called_modules(model.encoder.head) == [model.encoder.head]


def test_target_groups_expand_to_member_linears():
    model = Toy()
    targets = discover_targets(model, depth=3)
    groups = {"both": targets[:2]}
    fqns, cv = expand_target(model, "both", targets, groups)
    expected = [f for t in targets[:2] for f in expand_target(model, t, targets)[0]]
    assert fqns == expected and not cv
    # all_linear over overlapping targets counts each Linear once
    all_fqns, _ = expand_target(model, ALL_LINEAR, [*targets, "both"], groups)
    assert len(all_fqns) == len(set(all_fqns))


def test_int8_unaligned_linears_are_simulated_on_device():
    from precision import FakeInt8Linear, apply_precision

    model = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 9))
    x = torch.randn(4, 16)
    ref = model(x)
    applied = apply_precision(model, ["1"], "int8")
    assert applied == "int8 (1/1 simulated)"
    assert isinstance(model[1], FakeInt8Linear)
    out = model(x)
    assert out.shape == ref.shape and torch.allclose(out, ref, atol=0.05)
