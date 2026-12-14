"""Unit tests for ColorVideoVDP JOD metrics and evaluation aggregation/CLI."""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch import nn

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import evaluate  # noqa: E402
from harness.feedforward import load_checkpoint  # noqa: E402
from metrics import DEFAULT_CVVDP_DISPLAY, compute_jod, compute_jod_loss  # noqa: E402


def _test_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ComputeJodTests(unittest.TestCase):
    def setUp(self) -> None:
        self.device = _test_device()
        torch.manual_seed(42)

    def test_identical_images_return_perfect_jod_and_zero_loss(self) -> None:
        img = torch.rand(2, 3, 64, 64, device=self.device)
        jod = compute_jod(img, img)
        loss = compute_jod_loss(img, img)

        self.assertEqual(jod.shape, (2,))
        self.assertEqual(loss.shape, (2,))
        self.assertEqual(jod.dtype, torch.float32)
        self.assertEqual(jod.device.type, self.device.type)
        self.assertTrue(torch.allclose(jod, torch.full_like(jod, 10.0), atol=1e-4))
        self.assertTrue(torch.allclose(loss, torch.zeros_like(loss), atol=1e-4))

    def test_monotonic_degradation(self) -> None:
        ref = torch.rand(2, 3, 64, 64, device=self.device)
        noise = torch.randn_like(ref)
        mild = (ref + 0.02 * noise).clamp(0.0, 1.0)
        strong = (ref + 0.25 * noise).clamp(0.0, 1.0)

        jod_mild = compute_jod(ref, mild)
        jod_strong = compute_jod(ref, strong)
        loss_mild = compute_jod_loss(ref, mild)
        loss_strong = compute_jod_loss(ref, strong)

        self.assertTrue(torch.all(jod_mild < 10.0))
        self.assertTrue(torch.all(jod_strong < jod_mild))
        self.assertTrue(torch.all(loss_strong > loss_mild))
        self.assertTrue(torch.all(loss_mild > 0.0))

    def test_batch_independence(self) -> None:
        ref = torch.rand(3, 3, 64, 64, device=self.device)
        pred = ref.clone()
        pred[0] = (ref[0] + 0.01 * torch.randn_like(ref[0])).clamp(0.0, 1.0)
        pred[1] = (ref[1] + 0.06 * torch.randn_like(ref[1])).clamp(0.0, 1.0)
        pred[2] = (ref[2] + 0.20 * torch.randn_like(ref[2])).clamp(0.0, 1.0)

        batched = compute_jod(ref, pred)
        individual = torch.cat([compute_jod(ref[i : i + 1], pred[i : i + 1]) for i in range(3)])

        self.assertEqual(batched.shape, (3,))
        self.assertTrue(torch.allclose(batched, individual, atol=1e-4))

    def test_out_of_range_inputs_are_clipped_cleanly(self) -> None:
        ref = torch.linspace(-0.1, 1.1, 3 * 64 * 64, device=self.device).reshape(1, 3, 64, 64)
        pred = ref.clone()
        jod = compute_jod(ref, pred)

        self.assertTrue(torch.isfinite(jod).all())
        self.assertTrue(torch.allclose(jod, torch.tensor([10.0], device=self.device), atol=1e-4))

    def test_invalid_shapes_raise_value_error(self) -> None:
        good = torch.zeros(1, 3, 32, 32)
        with self.assertRaises(ValueError):
            compute_jod(good[0], good[0])
        with self.assertRaises(ValueError):
            compute_jod(good, torch.zeros(1, 3, 32, 16))
        with self.assertRaises(ValueError):
            compute_jod(torch.zeros(1, 4, 32, 32), torch.zeros(1, 4, 32, 32))

    def test_argument_order_passed_to_pycvvdp_predict(self) -> None:
        ref = torch.full((2, 3, 16, 16), 0.2)
        pred = torch.full((2, 3, 16, 16), 0.8)

        fake_metric = mock.MagicMock()
        fake_metric.predict.return_value = (torch.tensor([9.2, 9.4]), {})

        with mock.patch("metrics.get_cvvdp", return_value=fake_metric):
            result = compute_jod(ref, pred, display_name="standard_fhd")

        self.assertTrue(torch.allclose(result, torch.tensor([9.2, 9.4])))
        fake_metric.predict.assert_called_once()
        call_args, call_kwargs = fake_metric.predict.call_args
        self.assertTrue(torch.equal(call_args[0], pred))
        self.assertTrue(torch.equal(call_args[1], ref))
        self.assertEqual(call_kwargs.get("dim_order"), "BCHW")


class EvaluateHelpersTests(unittest.TestCase):
    def test_summarize_and_fp32_comparison_aggregation(self) -> None:
        per_scene = [
            {
                "scene": "s1",
                "psnr": 25.0,
                "lpips": 0.10,
                "jod": 8.0,
                "encode_ms": 100.0,
                "render_ms": 10.0,
                "peak_vram_mb": 900.0,
            },
            {
                "scene": "s2",
                "psnr": 27.0,
                "lpips": 0.20,
                "jod": 9.0,
                "encode_ms": 120.0,
                "render_ms": 14.0,
                "peak_vram_mb": 1100.0,
            },
        ]
        summary = evaluate.summarize(per_scene)
        self.assertAlmostEqual(summary["psnr"], 26.0)
        self.assertAlmostEqual(summary["lpips"], 0.15)
        self.assertAlmostEqual(summary["jod"], 8.5)
        self.assertAlmostEqual(summary["encode_ms"], 110.0)
        self.assertAlmostEqual(summary["render_ms"], 12.0)
        self.assertAlmostEqual(summary["peak_vram_mb"], 1100.0)

        comp_rows = [
            {
                "scene": "s1",
                "fp32_vs_gt": {
                    "psnr": 25.5,
                    "lpips": 0.09,
                    "jod": 8.4,
                    "encode_ms": 130.0,
                    "render_ms": 10.0,
                    "peak_vram_mb": 1000.0,
                },
                "quant_vs_fp32": {
                    "jod": 9.5,
                    "jod_loss": 0.5,
                    "psnr": 34.0,
                    "lpips": 0.02,
                },
                "delta_vs_gt": {"psnr": -0.5, "lpips": 0.01, "jod": -0.4},
            },
            {
                "scene": "s2",
                "fp32_vs_gt": {
                    "psnr": 27.5,
                    "lpips": 0.19,
                    "jod": 9.2,
                    "encode_ms": 150.0,
                    "render_ms": 12.0,
                    "peak_vram_mb": 1250.0,
                },
                "quant_vs_fp32": {
                    "jod": 9.7,
                    "jod_loss": 0.3,
                    "psnr": 36.0,
                    "lpips": 0.01,
                },
                "delta_vs_gt": {"psnr": -0.5, "lpips": 0.01, "jod": -0.2},
            },
        ]
        comp_summary = evaluate.summarize_fp32_comparison(comp_rows)
        self.assertAlmostEqual(comp_summary["fp32_vs_gt"]["jod"], 8.8)
        self.assertAlmostEqual(comp_summary["fp32_vs_gt"]["peak_vram_mb"], 1250.0)
        self.assertAlmostEqual(comp_summary["quant_vs_fp32"]["jod"], 9.6)
        self.assertAlmostEqual(comp_summary["quant_vs_fp32"]["jod_loss"], 0.4)
        self.assertAlmostEqual(comp_summary["quant_vs_fp32"]["psnr"], 35.0)
        self.assertAlmostEqual(comp_summary["quant_vs_fp32"]["lpips"], 0.015)
        self.assertAlmostEqual(comp_summary["delta_vs_gt"]["psnr"], -0.5)
        self.assertAlmostEqual(comp_summary["delta_vs_gt"]["lpips"], 0.01)
        self.assertAlmostEqual(comp_summary["delta_vs_gt"]["jod"], -0.3)

    def test_parse_args_validation_and_defaults(self) -> None:
        with mock.patch.object(
            sys,
            "argv",
            [
                "evaluate.py",
                "--weights",
                "w.ckpt",
                "--model",
                "mvsplat",
                "--experiment",
                "re10k",
            ],
        ):
            args = evaluate.parse_args()
        self.assertEqual(args.cvvdp_display, DEFAULT_CVVDP_DISPLAY)
        self.assertFalse(args.compare_fp32)

        with mock.patch.object(
            sys,
            "argv",
            [
                "evaluate.py",
                "--weights",
                "w.ckpt",
                "--config",
                "configs/mvsplat.yaml",
                "--compare-fp32",
                "--cvvdp-display",
                "standard_fhd",
            ],
        ):
            args = evaluate.parse_args()
        self.assertEqual(args.cvvdp_display, "standard_fhd")
        self.assertTrue(args.compare_fp32)

        with mock.patch.object(
            sys,
            "argv",
            [
                "evaluate.py",
                "--weights",
                "w.ckpt",
                "--model",
                "mvsplat",
                "--experiment",
                "re10k",
                "--compare-fp32",
            ],
        ):
            with self.assertRaises(SystemExit):
                evaluate.parse_args()

        with mock.patch.object(
            sys,
            "argv",
            [
                "evaluate.py",
                "--weights",
                "w.safetensors",
                "--model",
                "anysplat",
                "--experiment",
                "dl3dv",
                "--data-dir",
                "examples",
                "--llffhold",
                "3",
                "--max-views",
                "6",
            ],
        ):
            args = evaluate.parse_args()
        self.assertEqual(args.llffhold, 3)
        self.assertEqual(args.max_views, 6)
        self.assertEqual(args.data_dir, Path("examples").resolve())

        for bad_flag in (["--llffhold", "1"], ["--max-views", "1"]):
            with mock.patch.object(
                sys,
                "argv",
                [
                    "evaluate.py",
                    "--weights",
                    "w.safetensors",
                    "--model",
                    "anysplat",
                    "--experiment",
                    "dl3dv",
                    *bad_flag,
                ],
            ):
                with self.assertRaises(SystemExit):
                    evaluate.parse_args()


class AnySplatHarnessTests(unittest.TestCase):
    def test_load_checkpoint_assign_preserves_dtypes_and_parameters(self) -> None:
        model = nn.Sequential(nn.Linear(4, 4, bias=False), nn.Linear(4, 2, bias=False))
        state = {
            "0.weight": torch.randn(4, 4, dtype=torch.bfloat16),
            "1.weight": torch.randn(2, 4, dtype=torch.float32),
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "mixed.pt"
            torch.save(state, ckpt_path)
            load_checkpoint(model, ckpt_path, assign=True)

        self.assertIsInstance(model[0].weight, nn.Parameter)
        self.assertIsInstance(model[1].weight, nn.Parameter)
        self.assertEqual(model[0].weight.dtype, torch.bfloat16)
        self.assertEqual(model[1].weight.dtype, torch.float32)

    def test_anysplat_batches_split_and_max_views(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            scene_dir = Path(tmpdir) / "scene_a"
            scene_dir.mkdir()
            for idx in range(10):
                (scene_dir / f"frame_{idx:02d}.jpg").write_bytes(b"")

            fake_image_mod = types.ModuleType("src.utils.image")
            fake_image_mod.process_image = lambda _path: torch.zeros(3, 16, 16)
            fake_utils_mod = types.ModuleType("src.utils")
            fake_utils_mod.image = fake_image_mod
            fake_src_mod = types.ModuleType("src")
            fake_src_mod.utils = fake_utils_mod

            target_device = _test_device()
            orig_to = torch.Tensor.to

            def _to_device(tensor, *args, **kwargs):
                if args and args[0] == "cuda" and target_device.type != "cuda":
                    return orig_to(tensor, target_device, *args[1:], **kwargs)
                return orig_to(tensor, *args, **kwargs)

            with (
                mock.patch.dict(
                    sys.modules,
                    {
                        "src": fake_src_mod,
                        "src.utils": fake_utils_mod,
                        "src.utils.image": fake_image_mod,
                    },
                ),
                mock.patch.object(torch.Tensor, "to", _to_device),
            ):
                batches = list(
                    evaluate.anysplat_batches(
                        Path(tmpdir),
                        Path(tmpdir),
                        llffhold=3,
                        max_views=6,
                        max_scenes=1,
                    )
                )

            self.assertEqual(len(batches), 1)
            scene_name, batch = batches[0]
            self.assertEqual(scene_name, "scene_a")
            # 6 views with llffhold=3 -> targets at indices 0, 3 (2 views), context = 4 views.
            self.assertEqual(tuple(batch["context"]["image"].shape), (1, 4, 3, 16, 16))
            self.assertEqual(tuple(batch["target"]["image"].shape), (1, 2, 3, 16, 16))
            self.assertTrue(
                torch.allclose(batch["context"]["image"], torch.full((1, 4, 3, 16, 16), 0.5, device=target_device))
            )


if __name__ == "__main__":
    unittest.main()
