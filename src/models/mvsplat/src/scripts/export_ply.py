"""Export MVSplat's predicted 3D Gaussians for one scene as a standard 3DGS .ply.

Run from src/models/mvsplat:

    python -m src.scripts.export_ply --checkpoint ckpt/re10k.ckpt [--scene KEY]

Writes <out>/<scene>/ containing:
    gaussians.ply   standard 3DGS layout (logit opacity, log scales, wxyz quaternions,
                    SH up to --sh-degree), in the dataset's world coordinates
    cameras.json    context and target cameras (OpenCV c2w, normalized intrinsics)
    context/        the input views
    target_gt/      ground-truth held-out views
    direct/         the model's own render of the held-out views (full SH degree)

src.scripts.render_ply renders the .ply from these cameras.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from lightning_fabric.utilities.apply_func import apply_to_collection
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation
from torch.utils.data import default_collate

from src.config import load_typed_root_config
from src.dataset import get_dataset
from src.global_cfg import set_cfg
from src.misc.image_io import save_image
from src.model.decoder import get_decoder
from src.model.encoder import get_encoder
from src.model.model_wrapper import ModelWrapper

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


def ply_attribute_names(sh_degree: int) -> list[str]:
    num_rest = 3 * ((sh_degree + 1) ** 2 - 1)
    return (
        ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
        + [f"f_rest_{i}" for i in range(num_rest)]
        + ["opacity", "scale_0", "scale_1", "scale_2"]
        + ["rot_0", "rot_1", "rot_2", "rot_3"]
    )


def covariance_to_scale_rotation(
    covariances: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Split world-space covariances into per-axis std devs and wxyz quaternions."""
    # 3x3 matrices are cheap on the CPU, and cuSOLVER's batched eigh rejects
    # batches this large.
    covariances = covariances.detach().double().cpu()
    assert torch.isfinite(covariances).all(), "non-finite covariance"
    eigvals, eigvecs = torch.linalg.eigh(covariances)
    # eigh can return a reflection; flip one axis so the basis is a proper rotation.
    flip = torch.linalg.det(eigvecs) < 0
    eigvecs[flip, :, 0] *= -1
    scales = eigvals.clamp_min(1e-20).sqrt()
    xyzw = Rotation.from_matrix(eigvecs.cpu().numpy()).as_quat()
    wxyz = np.concatenate([xyzw[:, 3:], xyzw[:, :3]], axis=1)
    return scales.float().cpu().numpy(), wxyz.astype(np.float32)


def write_ply(
    path: Path,
    means: torch.Tensor,  # (g, 3)
    covariances: torch.Tensor,  # (g, 3, 3)
    harmonics: torch.Tensor,  # (g, 3, d_sh)
    opacities: torch.Tensor,  # (g,)
    sh_degree: int,
) -> None:
    g = means.shape[0]
    scales, quaternions = covariance_to_scale_rotation(covariances)
    sh = harmonics[:, :, : (sh_degree + 1) ** 2].float().cpu().numpy()
    opacity_logits = torch.logit(opacities.float().clamp(1e-6, 1 - 1e-6))

    columns = [
        means.float().cpu().numpy(),
        np.zeros((g, 3), dtype=np.float32),  # normals (unused)
        sh[:, :, 0],
        # 3DGS stores the remaining SH coefficients channel-major (all R, then G, B).
        sh[:, :, 1:].reshape(g, -1),
        opacity_logits.cpu().numpy()[:, None],
        np.log(scales),
        quaternions,
    ]
    data = np.concatenate(columns, axis=1).astype(np.float32)
    names = ply_attribute_names(sh_degree)
    assert data.shape[1] == len(names)

    vertices = np.empty(g, dtype=[(name, "f4") for name in names])
    for i, name in enumerate(names):
        vertices[name] = data[:, i]
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(vertices, "vertex")]).write(str(path))


def describe_views(views: dict) -> list[dict]:
    return [
        {
            "index": int(index),
            "c2w": c2w.tolist(),
            "intrinsics": k.tolist(),
            "near": float(near),
            "far": float(far),
        }
        for index, c2w, k, near, far in zip(
            views["index"][0],
            views["extrinsics"][0],
            views["intrinsics"][0],
            views["near"][0],
            views["far"][0],
        )
    ]


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = ((a.clamp(0, 1) - b.clamp(0, 1)) ** 2).mean()
    return (-10 * torch.log10(mse)).item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--scene", help="scene key; defaults to the first test scene")
    parser.add_argument("--experiment", default="re10k")
    parser.add_argument("--out", type=Path, default=Path("outputs/ply"))
    parser.add_argument(
        "--sh-degree",
        type=int,
        default=3,
        help="SH degree to store (3DGS viewers support up to 3; the model predicts 4)",
    )
    args = parser.parse_args()

    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg_dict = compose(
            "main",
            overrides=[
                f"+experiment={args.experiment}",
                "mode=test",
                "dataset/view_sampler=evaluation",
                f"checkpointing.load={args.checkpoint}",
            ],
        )
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)
    torch.manual_seed(cfg_dict.seed)
    device = torch.device("cuda")

    encoder, encoder_visualizer = get_encoder(cfg.model.encoder)
    model = ModelWrapper.load_from_checkpoint(
        args.checkpoint,
        map_location="cpu",
        optimizer_cfg=cfg.optimizer,
        test_cfg=cfg.test,
        train_cfg=cfg.train,
        encoder=encoder,
        encoder_visualizer=encoder_visualizer,
        decoder=get_decoder(cfg.model.decoder, cfg.dataset),
        losses=[],
        step_tracker=None,
    )
    model = model.to(device).eval()

    for example in get_dataset(cfg.dataset, "test", None):
        if args.scene is None or example["scene"] == args.scene:
            break
    else:
        raise SystemExit(f"Scene {args.scene!r} not found in the test set.")
    scene = example["scene"]

    batch = default_collate([example])
    batch = apply_to_collection(batch, torch.Tensor, lambda x: x.to(device))
    batch = model.data_shim(batch)
    context, target = batch["context"], batch["target"]
    _, _, _, h, w = target["image"].shape

    with torch.no_grad():
        gaussians = model.encoder(context, 0, deterministic=False)
        direct = model.decoder.forward(
            gaussians,
            target["extrinsics"],
            target["intrinsics"],
            target["near"],
            target["far"],
            (h, w),
        ).color[0]

    sh_degree = min(args.sh_degree, int(gaussians.harmonics.shape[-1] ** 0.5) - 1)
    out = args.out / scene
    ply_path = out / "gaussians.ply"
    write_ply(
        ply_path,
        gaussians.means[0],
        gaussians.covariances[0],
        gaussians.harmonics[0],
        gaussians.opacities[0],
        sh_degree,
    )

    cameras = {
        "scene": scene,
        "image_shape": [h, w],
        "background_color": list(cfg.dataset.background_color),
        "convention": "c2w is OpenCV (x right, y down, z forward); "
        "intrinsics are normalized by image width and height",
        "context": describe_views(context),
        "target": describe_views(target),
    }
    (out / "cameras.json").write_text(json.dumps(cameras, indent=2))

    for name, views in (("context", context), ("target_gt", target)):
        for index, image in zip(views["index"][0], views["image"][0]):
            save_image(image, out / name / f"{index:0>6}.png")
    scores = []
    for index, image, gt in zip(target["index"][0], direct, target["image"][0]):
        save_image(image, out / "direct" / f"{index:0>6}.png")
        scores.append(psnr(image, gt))

    print(f"scene:      {scene}")
    print(f"gaussians:  {gaussians.means.shape[1]:,} (SH degree {sh_degree} stored)")
    print(f"ply:        {ply_path} ({ply_path.stat().st_size / 1e6:.1f} MB)")
    print(f"direct render PSNR vs ground truth: {np.mean(scores):.2f} dB")


if __name__ == "__main__":
    main()
