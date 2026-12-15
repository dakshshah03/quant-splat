"""Apply one precision (fp16, fp8, int8) to a chosen set of ``nn.Linear`` modules.

The sweep (``tools/sweep.py``) quantizes one part of a model at a time, so it
needs the same three precisions for any set of Linear FQNs:

* ``int8``  W8A8 through torchao ``Int8DynamicActivationInt8WeightConfig``
  (per-row weight scales, dynamic per-token activation scales). torchao runs
  the int8 matmul of a Linear whose in- or out-features are not a multiple of 8
  on the CPU (``safe_int_mm``'s fallback), which is exact but very slow on large
  inputs, so those Linears get ``FakeInt8Linear`` instead: the same rounding,
  computed on the GPU in the original dtype. ``applied_precision`` then reads
  ``int8 (k/n simulated)``.
* ``fp8``   W8A8 in float8_e4m3fn. On GPUs with FP8 tensor cores (compute
  capability 8.9+, e.g. L4, L40S, H100) this is torchao
  ``Float8DynamicActivationFloat8WeightConfig`` with per-row scales, which
  stores the weights in fp8 and runs fp8 matmuls. Elsewhere (A100) it falls back
  to ``fp8_sim``: the same per-row weight / per-token activation rounding through
  float8_e4m3fn, but stored and computed in the original dtype, so its accuracy
  is meaningful and its VRAM and wall time are not.
* ``fp16``  the Linear weights are cast to float16, inputs are cast to float16
  on the way in, and outputs back to the caller's dtype on the way out.

Cost-volume precision is not handled here: it is the model's
``cost_volume_quant`` attribute (see ``quantize.py``).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable

import torch
from torch import nn
from torch.nn import functional as F

__all__ = [
    "LINEAR_PRECISIONS",
    "apply_precision",
    "fp8_native_supported",
    "int8_kernel_supported",
    "linear_fqns",
    "resolve_fp8_mode",
    "tensor_nbytes",
    "module_weight_bytes",
]

LINEAR_PRECISIONS = ("fp16", "fp8", "int8")
_FP8 = torch.float8_e4m3fn


def linear_fqns(model: nn.Module, prefix: str) -> list[str]:
    """FQNs of every ``nn.Linear`` at or under ``prefix`` (``""`` is the whole model)."""
    root = model.get_submodule(prefix) if prefix else model
    out = []
    for name, module in root.named_modules():
        if isinstance(module, nn.Linear):
            out.append(".".join(part for part in (prefix, name) if part))
    return out


def fp8_native_supported() -> bool:
    """True on a CUDA GPU with FP8 tensor cores (compute capability >= 8.9)."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)


def resolve_fp8_mode(requested: str = "auto") -> str:
    """Map ``auto`` / ``native`` / ``sim`` to ``fp8`` (native) or ``fp8_sim``."""
    if requested == "sim":
        return "fp8_sim"
    if requested == "native":
        if not fp8_native_supported():
            raise RuntimeError("native fp8 needs a GPU with compute capability >= 8.9")
        return "fp8"
    if requested != "auto":
        raise ValueError(f"fp8 mode must be auto, native, or sim; got {requested!r}")
    return "fp8" if fp8_native_supported() else "fp8_sim"


def apply_precision(
    model: nn.Module,
    fqns: Iterable[str],
    precision: str,
    *,
    fp8_mode: str = "auto",
) -> str:
    """Put each Linear named in ``fqns`` into ``precision``, in place.

    Returns the precision actually applied: ``fp16``, ``int8``, ``fp8``, or
    ``fp8_sim`` (see the module docstring).
    """
    fqns = list(dict.fromkeys(fqns))
    for fqn in fqns:
        if not isinstance(model.get_submodule(fqn), nn.Linear):
            raise ValueError(f"{fqn!r} is not an nn.Linear")
    if not fqns:
        return precision

    if precision == "fp16":
        for fqn in fqns:
            _cast_linear(model.get_submodule(fqn), torch.float16)
        return "fp16"
    if precision == "int8":
        from torchao.quantization import Int8DynamicActivationInt8WeightConfig

        unaligned = [f for f in fqns if not int8_kernel_supported(model.get_submodule(f))]
        aligned = [f for f in fqns if f not in set(unaligned)]
        for fqn in unaligned:
            _set_child(model, fqn, FakeInt8Linear.from_linear(model.get_submodule(fqn)))
        if aligned:
            _torchao(model, aligned, Int8DynamicActivationInt8WeightConfig(version=2))
        return f"int8 ({len(unaligned)}/{len(fqns)} simulated)" if unaligned else "int8"
    if precision == "fp8":
        mode = resolve_fp8_mode(fp8_mode)
        if mode == "fp8_sim":
            for fqn in fqns:
                _set_child(model, fqn, FakeFp8Linear.from_linear(model.get_submodule(fqn)))
            return "fp8_sim"
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerRow

        # torchao's fp8 kernels take bf16 activations; keep the rest of the model's dtype.
        for fqn in fqns:
            _cast_linear(model.get_submodule(fqn), torch.bfloat16)
        _torchao(model, fqns, Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()))
        return "fp8"
    raise ValueError(f"precision must be one of {LINEAR_PRECISIONS}; got {precision!r}")


def _torchao(model: nn.Module, fqns: list[str], config) -> None:
    from torchao.quantization import FqnToConfig, quantize_

    quantize_(model, FqnToConfig(OrderedDict((fqn, config) for fqn in fqns)), filter_fn=None)


def _set_child(model: nn.Module, fqn: str, new: nn.Module) -> None:
    parent_name, _, child = fqn.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, child, new)


def _cast_linear(linear: nn.Linear, dtype: torch.dtype) -> None:
    """Store ``linear`` in ``dtype`` and cast its input in and its output back."""
    linear.to(dtype)

    def cast_in(_module, args, kwargs):
        x = args[0]
        _module._qs_io_dtype = x.dtype
        return (x.to(dtype), *args[1:]), kwargs

    def cast_out(_module, _args, output):
        return output.to(_module._qs_io_dtype)

    linear.register_forward_pre_hook(cast_in, with_kwargs=True)
    linear.register_forward_hook(cast_out)


def _fp8_round(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Round ``x`` through float8_e4m3fn with one absmax scale per slice along ``dim``."""
    fp8_max = torch.finfo(_FP8).max
    scale = x.abs().amax(dim=dim, keepdim=True).float().clamp(min=1e-12) / fp8_max
    return ((x.float() / scale).to(_FP8).float() * scale).to(x.dtype)


def int8_kernel_supported(linear: nn.Linear) -> bool:
    """Whether torchao's int8 matmul runs on the GPU for this Linear (both dims multiples of 8)."""
    return linear.in_features % 8 == 0 and linear.out_features % 8 == 0


def _int8_round(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Round ``x`` to symmetric int8 with one absmax scale per slice along ``dim``."""
    scale = x.abs().amax(dim=dim, keepdim=True).float().clamp(min=1e-12) / 127.0
    return ((x.float() / scale).round().clamp(-127, 127) * scale).to(x.dtype)


class FakeInt8Linear(nn.Linear):
    """``nn.Linear`` whose weight (per output row) and input (per token) are rounded to int8."""

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "FakeInt8Linear":
        new = cls.__new__(cls)
        nn.Module.__init__(new)
        new.in_features, new.out_features = linear.in_features, linear.out_features
        with torch.no_grad():
            new.weight = nn.Parameter(_int8_round(linear.weight.detach(), dim=1), requires_grad=False)
        new.bias = linear.bias
        return new

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(_int8_round(x, dim=-1), self.weight, self.bias)


class FakeFp8Linear(nn.Linear):
    """``nn.Linear`` whose weight (per output row) and input (per token) are rounded through fp8."""

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "FakeFp8Linear":
        new = cls.__new__(cls)
        nn.Module.__init__(new)
        new.in_features, new.out_features = linear.in_features, linear.out_features
        with torch.no_grad():
            new.weight = nn.Parameter(_fp8_round(linear.weight.detach(), dim=1), requires_grad=False)
        new.bias = linear.bias
        return new

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(_fp8_round(x, dim=-1), self.weight, self.bias)


def tensor_nbytes(t: torch.Tensor) -> int:
    """Bytes a tensor holds, looking inside torchao tensor subclasses (int8 / fp8 data + scales)."""
    flatten = getattr(t, "__tensor_flatten__", None)
    if flatten is not None and type(t) not in (torch.Tensor, nn.Parameter):
        names, _ = flatten()
        return sum(tensor_nbytes(getattr(t, name)) for name in names)
    return t.numel() * t.element_size()


def module_weight_bytes(module: nn.Module) -> int:
    """Bytes of every parameter and buffer under ``module``, counted once each."""
    seen: set[int] = set()
    total = 0
    for tensor in [*module.parameters(), *module.buffers()]:
        if id(tensor) in seen:
            continue
        seen.add(id(tensor))
        total += tensor_nbytes(tensor)
    return total
