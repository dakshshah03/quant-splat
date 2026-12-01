"""Nested quantization configs that mirror a model's module tree.

Each level of the ``quantization`` mapping is one level of
``model.named_modules()``. ``encoder.depth_predictor.transformer.layers.0``
is written as:

.. code-block:: yaml

   quantization:
     encoder:
       depth_predictor:
         transformer:
           layers:
             0: *w8a8

A value is one of:

* a torchao config document (a mapping with ``_type``, optional ``_version``
  and ``_data``). It applies to every ``nn.Linear`` in that subtree, including
  the module itself when it is a Linear.
* ``null``: every ``nn.Linear`` in that subtree stays in full precision.
* any other mapping: child module names, one level further down.

Inside a module mapping, ``_config`` holds the config for that module's own
subtree, so a node can have a config and still override some children:

.. code-block:: yaml

   transformer:
     _config: *w8a8
     layers:
       5: null           # every Linear in layers.5 stays full precision

Keys are module names. A key may also be:

* a dotted path, short for nested levels: ``pretrained.blocks: ...``
* ``"*"``: any one module name at that level
* an index range or list: ``"0-5"``, ``"0,2,8-11"`` (ranges are inclusive and
  match purely numeric names such as ModuleList indices)

The most specific rule wins, regardless of order in the file: a deeper rule
beats a shallower one, and at equal depth a name beats a range or list, which
beats ``"*"``, compared from the top level down. Two equally specific rules
that match the same module with different configs are an error.

``resolve`` checks the tree against the model: every path must name existing
modules, and every non-null config must end up applying to at least one
``nn.Linear``. The result maps exact module FQNs to configs, which become a
``torchao.quantization.FqnToConfig``.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from torch import nn
from torchao.core.config import AOBaseConfig
from torchao.quantization import FqnToConfig

CONFIG_KEY = "_config"
_LEAF_KEYS = frozenset({"_type", "_version", "_data"})
_RANGE = re.compile(r"(\d+)-(\d+)")

# Specificity of one path segment.
_WILDCARD, _SET, _NAME = 0, 1, 2

DEFAULT_TARGETS: tuple[type[nn.Module], ...] = (nn.Linear,)


class QuantTreeError(ValueError):
    """The quantization tree is malformed or does not fit the model."""


@dataclass(frozen=True)
class Segment:
    """One level of a rule path: a name, a set of names / index ranges, or ``*``."""

    text: str
    kind: int
    names: frozenset[str] = frozenset()
    ranges: tuple[tuple[int, int], ...] = ()

    def matches(self, name: str) -> bool:
        if self.kind == _WILDCARD or name in self.names:
            return True
        if self.ranges and name.isdigit():
            index = int(name)
            return any(lo <= index <= hi for lo, hi in self.ranges)
        return False


@dataclass(frozen=True)
class Rule:
    """A config (or ``None``) for every target module under ``path``."""

    path: tuple[Segment, ...]
    config: AOBaseConfig | None

    @property
    def key(self) -> str:
        return ".".join(segment.text for segment in self.path) or "<model>"

    @property
    def specificity(self) -> tuple[int, tuple[int, ...]]:
        return len(self.path), tuple(segment.kind for segment in self.path)

    def covers(self, parts: tuple[str, ...]) -> bool:
        """True when ``parts`` (a module FQN split on ".") is in this rule's subtree."""
        return len(self.path) <= len(parts) and all(
            segment.matches(name) for segment, name in zip(self.path, parts)
        )

    def names_exactly(self, parts: tuple[str, ...]) -> bool:
        return len(self.path) == len(parts) and self.covers(parts)


@dataclass
class Resolution:
    """Which config each target module gets, and which rule decided it."""

    assignments: OrderedDict[str, AOBaseConfig | None]
    winners: dict[str, list[str]] = field(default_factory=dict)  # rule key -> module FQNs
    unassigned: list[str] = field(default_factory=list)  # targets no rule covers

    def fqn_config(self) -> FqnToConfig:
        """Exact-FQN ``FqnToConfig`` for ``quantize_(..., filter_fn=None)``."""
        return FqnToConfig(
            OrderedDict(
                (fqn, config)
                for fqn, config in self.assignments.items()
                if config is not None
            )
        )


LeafParser = Callable[[str, Any], AOBaseConfig]


def parse_tree(raw: Any, parse_config: LeafParser) -> tuple[Rule, ...]:
    """Flatten a nested ``quantization`` mapping into rules.

    ``parse_config(path, document)`` turns a ``_type`` document into a torchao
    config; ``path`` is only used in error messages.
    """
    if raw is None:
        return ()
    rules: dict[str, Rule] = {}

    def add(path: tuple[Segment, ...], config: AOBaseConfig | None) -> None:
        rule = Rule(path, config)
        if rule.key in rules:
            raise QuantTreeError(f"Quantization path {rule.key!r} is set more than once")
        rules[rule.key] = rule

    def walk(node: Any, path: tuple[Segment, ...]) -> None:
        where = ".".join(segment.text for segment in path) or "quantization"
        if node is None:
            add(path, None)
            return
        if not isinstance(node, Mapping):
            raise QuantTreeError(
                f"{where}: expected child modules, a torchao config (_type, _data), "
                f"or null; got {type(node).__name__} {node!r}"
            )
        if "_type" in node:
            add(path, parse_config(where, node))
            return
        if not node:
            raise QuantTreeError(f"{where}: empty mapping; use null or a torchao config")
        stray = sorted(key for key in node if isinstance(key, str) and key in _LEAF_KEYS)
        if stray:
            raise QuantTreeError(f"{where}: {stray} without _type")
        for key, child in node.items():
            if key == CONFIG_KEY:
                if isinstance(child, Mapping) and "_type" not in child:
                    raise QuantTreeError(
                        f"{where}.{CONFIG_KEY} must be a torchao config or null, "
                        "not child modules"
                    )
                walk(child, path)
                continue
            walk(child, path + _parse_key(key, where))

    walk(raw, ())
    return tuple(rules.values())


def resolve(
    rules: tuple[Rule, ...],
    model: nn.Module,
    targets: tuple[type[nn.Module], ...] = DEFAULT_TARGETS,
) -> Resolution:
    """Assign each target module in ``model`` the config of its most specific rule."""
    modules = OrderedDict(
        (fqn, tuple(fqn.split(".")) if fqn else ()) for fqn, _ in model.named_modules()
    )
    for rule in rules:
        if not any(rule.names_exactly(parts) for parts in modules.values()):
            raise QuantTreeError(_no_module_message(rule, modules))

    resolution = Resolution(OrderedDict())
    for fqn, module in model.named_modules():
        if not isinstance(module, targets):
            continue
        parts = modules[fqn]
        covering = [rule for rule in rules if rule.covers(parts)]
        if not covering:
            resolution.unassigned.append(fqn)
            continue
        best = max(rule.specificity for rule in covering)
        top = [rule for rule in covering if rule.specificity == best]
        if any(rule.config != top[0].config for rule in top[1:]):
            keys = ", ".join(repr(rule.key) for rule in top)
            raise QuantTreeError(
                f"{fqn} is matched equally specifically by {keys} with different "
                "configs. Add a more specific entry for it."
            )
        resolution.assignments[fqn] = top[0].config
        resolution.winners.setdefault(top[0].key, []).append(fqn)

    names = "/".join(target.__name__ for target in targets)
    for rule in rules:
        if rule.config is not None and rule.key not in resolution.winners:
            raise QuantTreeError(
                f"{rule.key!r} ({type(rule.config).__name__}) applies to no {names} "
                "module: its subtree has none, or more specific entries override "
                "all of them."
            )
    return resolution


def _parse_key(key: Any, where: str) -> tuple[Segment, ...]:
    if isinstance(key, bool):
        raise QuantTreeError(
            f"{where}: key {key!r} was read as a boolean (YAML treats yes/no/on/off "
            "that way); quote it"
        )
    if isinstance(key, int):
        key = str(key)
    if not isinstance(key, str) or key == "":
        raise QuantTreeError(f"{where}: module keys must be non-empty names, got {key!r}")
    if key.startswith("_"):
        raise QuantTreeError(
            f"{where}: unknown reserved key {key!r} (only {CONFIG_KEY!r} is allowed)"
        )
    return tuple(_parse_segment(part, f"{where}.{key}") for part in key.split("."))


def _parse_segment(text: str, where: str) -> Segment:
    text = text.strip()
    if text == "":
        raise QuantTreeError(f"{where}: empty path segment")
    if text == "*":
        return Segment(text, _WILDCARD)
    if "," not in text and not _RANGE.fullmatch(text):
        if "*" in text:
            raise QuantTreeError(
                f"{where}: {text!r} - only a whole-segment '*' is supported, "
                "not partial globs"
            )
        return Segment(text, _NAME, names=frozenset({text}))

    names: set[str] = set()
    ranges: list[tuple[int, int]] = []
    for item in (part.strip() for part in text.split(",")):
        match = _RANGE.fullmatch(item)
        if match:
            lo, hi = int(match[1]), int(match[2])
            if lo > hi:
                raise QuantTreeError(f"{where}: range {item!r} is empty")
            ranges.append((lo, hi))
        elif item == "" or "*" in item:
            raise QuantTreeError(f"{where}: bad list item {item!r} in {text!r}")
        else:
            names.add(item)
    return Segment(text, _SET, names=frozenset(names), ranges=tuple(ranges))


def _no_module_message(rule: Rule, modules: Mapping[str, tuple[str, ...]]) -> str:
    """Say how far ``rule.path`` gets into the model and what exists there."""
    depth = 0
    for depth in range(len(rule.path), 0, -1):
        prefix = Rule(rule.path[:depth], None)
        if any(prefix.names_exactly(parts) for parts in modules.values()):
            break
    else:
        depth = 0
    parents = [
        parts for parts in modules.values()
        if len(parts) == depth and Rule(rule.path[:depth], None).names_exactly(parts)
    ]
    children = sorted(
        {
            parts[depth]
            for parts in modules.values()
            if len(parts) == depth + 1 and any(parts[:depth] == parent for parent in parents)
        },
        key=lambda name: (not name.isdigit(), int(name) if name.isdigit() else 0, name),
    )
    found = ".".join(segment.text for segment in rule.path[:depth]) or "the model root"
    missing = rule.path[depth].text
    preview = ", ".join(children[:20]) + (", ..." if len(children) > 20 else "")
    return (
        f"Quantization path {rule.key!r} matches no module: {missing!r} is not a "
        f"child of {found}. Children there: {preview or 'none'}."
    )
