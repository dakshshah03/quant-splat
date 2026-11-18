"""Render a standard 3DGS .ply with MVSplat's CUDA rasterizer.

Run from src/models/mvsplat on a folder written by src.scripts.export_ply:

    python -m src.scripts.render_ply outputs/ply/<scene> [--frames 60] [--size H W]

Uses only the .ply and cameras.json. It renders the held-out target views (scored
against target_gt/ and direct/ when present) and a camera path between the two
context views, saved as PNG frames plus path.mp4 when ffmpeg is available.
"""

import argparse
import json
import shutil
import subprocess
from math import isqrt
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from plyfile import PlyData
from scipy.spatial.transform import Rotation, Slerp

from src.misc.image_io import save_image
from src.model.decoder.cuda_splatting import render_cuda


def quaternion_wxyz_to_matrix(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True)
    r, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z), 2 * (x * y - r * z), 2 * (x * z + r * y),
            2 * (x * y + r * z), 1 - 2 * (x * x + z * z), 2 * (y * z - r * x),
            2 * (x * z - r * y), 2 * (y * z + r * x), 1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)


def load_ply(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    vertices = PlyData.read(str(path))["vertex"]

    def columns(*names: str) -> torch.Tensor:
        stacked = np.stack([np.asarray(vertices[name]) for name in names], axis=-1)
        return torch.tensor(stacked, dtype=torch.float32, device=device)

    rest_names = sorted(
        (p.name for p in vertices.properties if p.name.startswith("f_rest_")),
        key=lambda name: int(name.rsplit("_", 1)[1]),
    )
    d_sh = 1 + len(rest_names) // 3
    assert isqrt(d_sh) ** 2 == d_sh, f"unexpected f_rest count {len(rest_names)}"

    dc = columns("f_dc_0", "f_dc_1", "f_dc_2")[:, :, None]
    if rest_names:
        rest = columns(*rest_names).reshape(len(dc), 3, d_sh - 1)
        harmonics = torch.cat([dc, rest], dim=-1)
    else:
        harmonics = dc

    rotations = quaternion_wxyz_to_matrix(columns("rot_0", "rot_1", "rot_2", "rot_3"))
    variances = columns("scale_0", "scale_1", "scale_2").exp() ** 2
    covariances = rotations @ variances.diag_embed() @ rotations.transpose(-1, -2)

    return {
        "means": columns("x", "y", "z"),
        "covariances": covariances,
        "harmonics": harmonics,
        "opacities": columns("opacity")[:, 0].sigmoid(),
    }


def render(gaussians, c2w, intrinsics, near, far, image_shape, background):
    device = gaussians["means"].device

    def batched(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)[None]

    return render_cuda(
        batched(c2w),
        batched(intrinsics),
        batched(near),
        batched(far),
        image_shape,
        batched(background),
        gaussians["means"][None],
        gaussians["covariances"][None],
        gaussians["harmonics"][None],
        gaussians["opacities"][None],
    )[0]


def load_png(path: Path) -> torch.Tensor:
    array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255
    return torch.from_numpy(array).permute(2, 0, 1)


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = ((a.clamp(0, 1) - b.clamp(0, 1)) ** 2).mean()
    return (-10 * torch.log10(mse)).item()


def camera_path(start: dict, end: dict, frames: int) -> list[np.ndarray]:
    poses = np.array([start["c2w"], end["c2w"]], dtype=np.float64)
    slerp = Slerp([0, 1], Rotation.from_matrix(poses[:, :3, :3]))
    path = []
    for t in np.linspace(0, 1, frames):
        c2w = np.eye(4)
        c2w[:3, :3] = slerp([t]).as_matrix()[0]
        c2w[:3, 3] = (1 - t) * poses[0, :3, 3] + t * poses[1, :3, 3]
        path.append(c2w)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("scene_dir", type=Path)
    parser.add_argument("--ply", type=Path, help="defaults to <scene_dir>/gaussians.ply")
    parser.add_argument("--out", type=Path, help="defaults to <scene_dir>/renders")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--size", type=int, nargs=2, metavar=("H", "W"))
    args = parser.parse_args()

    ply_path = args.ply or args.scene_dir / "gaussians.ply"
    out = args.out or args.scene_dir / "renders"
    cameras = json.loads((args.scene_dir / "cameras.json").read_text())
    image_shape = tuple(args.size or cameras["image_shape"])
    background = cameras["background_color"]
    device = torch.device("cuda")

    gaussians = load_ply(ply_path, device)
    degree = isqrt(gaussians["harmonics"].shape[-1]) - 1
    print(f"loaded {len(gaussians['means']):,} gaussians (SH degree {degree})")

    with torch.no_grad():
        vs_gt, vs_direct = [], []
        for view in cameras["target"]:
            name = f"{view['index']:0>6}.png"
            image = render(
                gaussians, view["c2w"], view["intrinsics"],
                view["near"], view["far"], image_shape, background,
            ).cpu()
            save_image(image, out / "target" / name)
            if args.size is None:
                for scores, folder in ((vs_gt, "target_gt"), (vs_direct, "direct")):
                    reference = args.scene_dir / folder / name
                    if reference.exists():
                        scores.append(psnr(image, load_png(reference)))
        if vs_gt:
            print(f"PLY render PSNR vs ground truth:  {np.mean(vs_gt):.2f} dB")
        if vs_direct:
            print(f"PLY render PSNR vs direct render: {np.mean(vs_direct):.2f} dB")

        start, end = cameras["context"][0], cameras["context"][-1]
        frames_dir = out / "path"
        for i, c2w in enumerate(camera_path(start, end, args.frames)):
            image = render(
                gaussians, c2w, start["intrinsics"],
                start["near"], start["far"], image_shape, background,
            )
            save_image(image, frames_dir / f"{i:0>4}.png")
    print(f"wrote {out / 'target'} and {args.frames} path frames to {frames_dir}")

    if shutil.which("ffmpeg"):
        video = out / "path.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30",
             "-i", str(frames_dir / "%04d.png"), "-pix_fmt", "yuv420p", str(video)],
            check=True,
        )
        print(f"wrote {video}")


if __name__ == "__main__":
    main()
