# dinov2 (vendored)

Pinned subset of [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)
at commit `85a24602099d397264d5b30461ad7f3bfd726ca1` (2024-10-26), the last
upstream revision from the period DepthSplat was developed and released against.

Upstream DepthSplat builds its monocular ViT with

```python
torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
```

which clones DINOv2's GitHub `main` branch and downloads ImageNet-pretrained
weights every time the model is constructed. That needs network access, is not
reproducible (it follows `main`), and the downloaded weights are immediately
overwritten when a DepthSplat checkpoint is loaded.

DepthSplat now imports `dinov2.hub.backbones` from this package instead. Only
the files that backbone needs are included, unmodified:

- `dinov2/__init__.py`
- `dinov2/hub/{__init__,backbones,utils}.py`
- `dinov2/layers/*.py`
- `dinov2/models/*.py`

xFormers is optional. Without it, `MemEffAttention` falls back to standard
PyTorch attention (upstream emits a `xFormers is not available` warning on import).

Licensed under Apache-2.0; see [LICENSE](LICENSE).
