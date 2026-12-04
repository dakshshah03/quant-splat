"""Static VRAM and FLOP budget for AnySplat inference, by phase.

Dependency-free (no torch). Derived from reading the code in
src/models/anysplat and the tensor inventory of the released
lhjiang/anysplat model.safetensors (1,190,736,456 params). See
docs/anysplat_quantization.md for the walkthrough of each term.

    python tools/anysplat_budget.py                      # 448x448, several view counts
    python tools/anysplat_budget.py --views 2 8 32 --hw 448 448 --keep 0.5

``--keep`` is the voxelization keep ratio: Gaussians after voxel fusion
divided by V*H*W. 1.0 is the upper bound (no two pixels share a voxel).
The encoder prints the real value ("voxelize ratio") on every forward pass.

The model assumes batch size 1, the eval-mode code path (no distillation),
and that PyTorch frees a tensor as soon as its last reference is dropped.
Activation peaks are estimates of the largest set of live tensors. Allocator
fragmentation and CUDA workspaces are not included.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

MIB = 2**20
GIB = 2**30

# Exact counts from the model.safetensors header.
AGG_PARAMS = 909_112_320  # VGGT aggregator (DINOv2-L patch embed + 24 frame + 24 global blocks), bf16
AGG_LINEAR = 905_969_664  # of which nn.Linear weights (72 blocks x qkv/proj/fc1/fc2)
AGG_LINEAR_ROWS = 72 * (3072 + 1024 + 4096 + 1024)
CAM_PARAMS = 216_174_610  # camera head, fp32; 4-block 2048-d trunk, run 4 times on V tokens
CAM_LINEAR = 216_034_304
CAM_LINEAR_ROWS = 4 * (6144 + 2048 + 8192 + 2048) + 2048 + 6144 + 1024 + 9
DEPTH_HEAD_PARAMS = 32_654_562  # DPT, Conv2d only, fp32
GS_HEAD_PARAMS = 32_794_964  # DPT + 84-channel Gaussian output, Conv2d only, fp32

PATCH = 14
SPECIAL_TOKENS = 5  # camera + 4 register tokens per frame
DPT_CHUNK = 8  # frames_chunk_size default of both DPT heads
RAW_GS = 83  # opacity logit + 3 scale + 4 rotation + 75 SH (degree 4)
GS_OUT = RAW_GS + 1  # + confidence


@dataclass(frozen=True)
class WeightScheme:
    name: str
    agg_linear_bytes: float  # per weight
    cam_linear_bytes: float
    heads_bytes: float  # DPT convs (torchao Linear configs do not touch these)
    note: str


SCHEMES = [
    WeightScheme("as released", 2, 4, 4, "aggregator bf16, heads fp32"),
    WeightScheme("cam head -> bf16", 2, 2, 4, "dtype cast, no quantization"),
    WeightScheme("W8 agg", 1, 4, 4, "Int8DynamicActivationInt8Weight or Int8WeightOnly on aggregator"),
    WeightScheme("W8 agg + W8 cam", 1, 1, 4, "+ Int8WeightOnly on camera head"),
    WeightScheme("W4 agg + W8 cam", 0.5 + 4 / 128, 1, 4, "Int4WeightOnly(group 128) on aggregator"),
    WeightScheme("W4 agg + W8 cam + bf16 DPT", 0.5 + 4 / 128, 1, 2, "+ DPT heads cast to bf16"),
]


def weight_bytes(s: WeightScheme) -> float:
    agg_other = AGG_PARAMS - AGG_LINEAR
    cam_other = CAM_PARAMS - CAM_LINEAR
    scales = 0.0
    if s.agg_linear_bytes == 1:
        scales += AGG_LINEAR_ROWS * 4
    if s.cam_linear_bytes == 1:
        scales += CAM_LINEAR_ROWS * 4
    return (
        AGG_LINEAR * s.agg_linear_bytes
        + agg_other * 2
        + CAM_LINEAR * s.cam_linear_bytes
        + cam_other * 4
        + (DEPTH_HEAD_PARAMS + GS_HEAD_PARAMS) * s.heads_bytes
        + scales
    )


def activation_phases(v: int, h: int, w: int, keep: float) -> dict[str, float]:
    """Peak live activation bytes in each phase of EncoderAnySplat.forward + decoder."""
    hw = h * w
    p = (h // PATCH) * (w // PATCH) + SPECIAL_TOKENS
    c = min(v, DPT_CHUNK)
    ch = 4 * hw  # bytes of one fp32 channel of one full-resolution view

    # Aggregator. Weights are bf16 but the residual stream is fp32: DINOv2's
    # final LayerNorm runs in fp32 under autocast and every block adds its bf16
    # branch back onto that fp32 stream. Layers 4, 11, 17, 23 are kept as
    # cat(frame, global) = 2048 channels.
    saved_tokens = 4 * v * p * 2048 * 4
    block_transient = v * p * (2 * 1024 * 4 + 4096 * 2 + 3072 * 2)
    agg = saved_tokens + block_transient

    # Per-view full-resolution outputs that live from the depth head onward:
    # depth, depth_conf, pts_all (3).
    geo = 5 * v * ch
    # One [H, W, 128] fp32 UV positional embedding per DPT call, expanded (not copied).
    pos_grid = 128 * ch

    # Depth head chunk: 128-channel map interpolated to H x W, then
    # out + pos_embed allocates a second 128-channel map.
    depth_head = saved_tokens + c * 256 * ch + pos_grid

    # Gaussian head chunk: interpolated 128-ch map, input_merger conv (128) and
    # its non-inplace ReLU (128) are live together; same again at out + direct.
    gs_chunk = saved_tokens + geo + (v - c) * GS_OUT * ch + c * 384 * ch + pos_grid
    gs_cat = saved_tokens + geo + 2 * v * GS_OUT * ch  # torch.cat of chunk outputs

    # voxelizaton_with_fusion (tokens freed by then). `out` (84 ch) stays live
    # until forward returns. Inside: pts3d permute/flatten copies (3+3),
    # int voxel indices (3), torch.unique scratch (~6), flattened conf (1),
    # anchor_feats_flat (83), conf_exp + weights (2), weighted_pts (3),
    # weighted_feats (83), and the fused voxel features and points.
    vox = (GS_OUT * v + 5 * v + (187 + (RAW_GS + 3) * keep) * v) * ch

    # pad_tensor_list stacks a second copy of the voxel features / points, then
    # the adapter builds covariances (9), SH (75), scales, rotations, opacity.
    adapter = (GS_OUT * v + 5 * v + (2 * (RAW_GS + 3) + 93) * keep * v) * ch

    # Decoder: Gaussians (~96 floats) + harmonics.permute().contiguous() (75)
    # + gsplat per-camera projection / tile-intersection buffers (~40, assumed).
    decoder = (2 * v + (96 + 75 + 40) * keep * v) * ch

    return {
        "aggregator": agg,
        "depth head": depth_head + geo,
        "gs head (chunk)": gs_chunk,
        "gs head (cat)": gs_cat,
        "voxelize": vox,
        "adapter": adapter,
        "decoder": decoder,
    }


def flops(v: int, h: int, w: int) -> dict[str, float]:
    """Multiply-add x2 FLOPs per forward pass, by part."""
    p = (h // PATCH) * (w // PATCH) + SPECIAL_TOKENS
    ph, pw = h // PATCH, w // PATCH
    hw = h * w
    g1 = (4 * ph) * (4 * pw)  # DPT layer-1 grid
    g0 = (8 * ph) * (8 * pw)  # refinenet1 output grid
    conv = lambda cin, cout, k, n: 2 * cin * cout * k * k * n  # noqa: E731

    gemm = 2 * AGG_LINEAR * p * v
    local_attn = 2 * 24 * 4 * p * p * 1024 * v  # DINOv2 + frame blocks
    global_attn = 24 * 4 * (p * v) ** 2 * 1024
    dpt_trunk = (
        conv(2048, 256 + 512 + 1024 + 1024, 1, ph * pw)
        + conv(256, 256, 4, ph * pw) + conv(512, 512, 2, ph * pw) + conv(1024, 1024, 3, ph * pw // 4)
        + conv(256, 256, 3, g1) + conv(512, 256, 3, g1 // 4) + conv(1024, 256, 3, g1 // 16) + conv(1024, 256, 3, g1 // 64)
        + 4 * conv(256, 256, 3, g1) + 4 * conv(256, 256, 3, g1 // 4) + 4 * conv(256, 256, 3, g1 // 16) + 2 * conv(256, 256, 3, g1 // 64)
        + conv(256, 256, 1, g0) + conv(256, 128, 3, g0)
    )
    depth_head = dpt_trunk + conv(128, 32, 3, hw)
    gs_head = dpt_trunk + conv(3, 128, 7, hw) + conv(128, 128, 3, hw) + conv(128, GS_OUT, 1, hw)
    return {
        "aggregator linear (bf16)": gemm,
        "frame/DINO attention": local_attn,
        "global attention": global_attn,
        "DPT heads (fp32)": v * (depth_head + gs_head),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--views", type=int, nargs="+", default=[2, 4, 8, 16, 32, 64])
    parser.add_argument("--hw", type=int, nargs=2, default=[448, 448], metavar=("H", "W"))
    parser.add_argument("--keep", type=float, default=1.0, help="voxelization keep ratio")
    args = parser.parse_args()
    h, w = args.hw

    print(f"Weights (GiB)")
    base = weight_bytes(SCHEMES[0])
    for s in SCHEMES:
        b = weight_bytes(s)
        print(f"  {s.name:30s} {b / GIB:6.2f}  ({(b - base) / GIB:+.2f})  {s.note}")

    print(f"\nActivation peak by phase (GiB), {h}x{w}, keep ratio {args.keep}")
    names = list(activation_phases(1, h, w, args.keep))
    print("  " + "V".rjust(4) + "".join(n.rjust(17) for n in names) + "   peak phase")
    peaks = {}
    for v in args.views:
        ph = activation_phases(v, h, w, args.keep)
        top = max(ph, key=ph.get)
        peaks[v] = ph[top]
        print("  " + str(v).rjust(4) + "".join(f"{ph[n] / GIB:17.2f}" for n in names) + f"   {top}")

    print(f"\nPeak VRAM estimate (GiB) = weights + activation peak")
    print("  " + "V".rjust(4) + "".join(s.name[:22].rjust(24) for s in SCHEMES[:1] + SCHEMES[3:5]) + "   weight share (as released)")
    for v in args.views:
        cells = []
        for s in SCHEMES[:1] + SCHEMES[3:5]:
            cells.append(f"{(weight_bytes(s) + peaks[v]) / GIB:24.2f}")
        share = base / (base + peaks[v])
        print("  " + str(v).rjust(4) + "".join(cells) + f"   {share:6.0%}")

    print(f"\nFLOPs per forward (TFLOP), {h}x{w}")
    names = list(flops(1, h, w))
    print("  " + "V".rjust(4) + "".join(n[:24].rjust(26) for n in names) + "   global attn share")
    for v in args.views:
        f = flops(v, h, w)
        share = f["global attention"] / sum(f.values())
        print("  " + str(v).rjust(4) + "".join(f"{f[n] / 1e12:26.2f}" for n in names) + f"   {share:6.0%}")


if __name__ == "__main__":
    main()
