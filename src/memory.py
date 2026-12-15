"""VRAM of weights vs. activations, per module.

``weight_mib`` is static: the bytes a module's parameters and buffers take up
on the device, counting the int8 / fp8 data and scales inside torchao tensor
subclasses (``precision.tensor_nbytes``).

``activation_peak_mib`` is measured: one pass over a scene with hooks on the
named modules, recording the most memory each needed above what was allocated
when its forward started. That is its activations and temporaries (including
dequantized copies and quantized activation buffers), not its weights, which
were already resident. A module called several times per scene reports its
largest call; a ``ModuleList`` / ``ModuleDict`` reports its largest member call.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import torch
from torch import nn

from precision import module_weight_bytes

MIB = 2**20

__all__ = ["activation_peak_mib", "weight_mib", "weights_vs_activations"]


def weight_mib(model: nn.Module, fqns: Iterable[str]) -> dict[str, float]:
    return {fqn: module_weight_bytes(model.get_submodule(fqn)) / MIB for fqn in fqns}


def _disjoint_groups(fqns: list[str]) -> list[list[str]]:
    """Split ``fqns`` into groups with no module nested inside another of its group."""
    groups: list[list[str]] = []
    for fqn in fqns:
        for group in groups:
            if not any(_nested(fqn, other) for other in group):
                group.append(fqn)
                break
        else:
            groups.append([fqn])
    return groups


def _nested(a: str, b: str) -> bool:
    return a == b or a.startswith(b + ".") or b.startswith(a + ".")


def _called_modules(module: nn.Module) -> list[nn.Module]:
    """``module``, or for a container that is never called, the modules inside it that are."""
    if isinstance(module, (nn.ModuleList, nn.ModuleDict)):
        return [m for child in module.children() for m in _called_modules(child)]
    return [module]


@torch.no_grad()
def activation_peak_mib(
    model: nn.Module,
    fqns: Iterable[str],
    run: Callable[[], object],
) -> dict[str, float]:
    """Peak memory above entry for each module in ``fqns`` during ``run()``.

    Nested modules cannot share one pass (each hook resets CUDA's peak counter),
    so ``run`` is called once per group of non-nested modules.
    """
    fqns = list(dict.fromkeys(fqns))
    result: dict[str, float] = {}
    for group in _disjoint_groups(fqns):
        entry: dict[str, int] = {}
        peaks: dict[str, int] = {name: 0 for name in group}
        handles = []

        def start(name):
            def hook(*_):
                torch.cuda.synchronize()
                entry[name] = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()

            return hook

        def stop(name):
            def hook(*_):
                torch.cuda.synchronize()
                peaks[name] = max(peaks[name], torch.cuda.max_memory_allocated() - entry[name])

            return hook

        for name in group:
            # A ModuleList / ModuleDict is never called itself: hook its members,
            # one after another, and report the largest.
            for module in _called_modules(model.get_submodule(name)):
                handles.append(module.register_forward_pre_hook(start(name)))
                handles.append(module.register_forward_hook(stop(name)))
        try:
            run()
        finally:
            for handle in handles:
                handle.remove()
        result.update({name: peaks[name] / MIB for name in group})
    return result


def weights_vs_activations(
    model: nn.Module,
    fqns: Iterable[str],
    run: Callable[[], object],
) -> dict[str, dict[str, float]]:
    """``{fqn: {"weights_mib", "activation_peak_mib"}}`` for each module in ``fqns``."""
    fqns = list(dict.fromkeys(fqns))
    weights = weight_mib(model, fqns)
    acts = activation_peak_mib(model, fqns, run)
    return {
        fqn: {"weights_mib": weights[fqn], "activation_peak_mib": acts[fqn]} for fqn in fqns
    }
