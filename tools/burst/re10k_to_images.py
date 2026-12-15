"""Write RE10K test scenes as image folders for pose-free AnySplat evaluation.

evaluate.py drives AnySplat from folders of images (``--data-dir``), one folder
per scene; every ``--llffhold``-th image is a target view, the rest are context.
This takes the scenes of the RE10K test subset that have an entry in the
evaluation index (the scenes MVSplat and DepthSplat are evaluated on), and for
each writes ``--frames`` frames spaced evenly between the two context views of
that entry. Frames are the dataset's own JPEG bytes, written unchanged.

    python tools/burst/re10k_to_images.py \\
      --re10k src/models/mvsplat/datasets/re10k \\
      --index src/models/mvsplat/assets/evaluation_index_re10k.json \\
      --out datasets/anysplat_re10k --scenes 20
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--re10k", type=Path, required=True, help="RE10K root with test/index.json")
    p.add_argument("--index", type=Path, required=True, help="evaluation_index_re10k.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scenes", type=int, default=20)
    p.add_argument("--frames", type=int, default=8)
    args = p.parse_args()

    chunk_of = json.loads((args.re10k / "test" / "index.json").read_text())
    evaluation = json.loads(args.index.read_text())
    wanted = [s for s in sorted(chunk_of) if evaluation.get(s)][: args.scenes]
    if not wanted:
        raise SystemExit("no RE10K test scene has an evaluation index entry")

    by_chunk: dict[str, list[str]] = {}
    for scene in wanted:
        by_chunk.setdefault(chunk_of[scene], []).append(scene)

    written = 0
    for chunk_name, scenes in by_chunk.items():
        chunk = torch.load(args.re10k / "test" / chunk_name, weights_only=False)
        examples = {example["key"]: example for example in chunk}
        for scene in scenes:
            example = examples[scene]
            c0, c1 = sorted(evaluation[scene]["context"])
            n = args.frames
            frames = sorted({round(c0 + i * (c1 - c0) / (n - 1)) for i in range(n)})
            folder = args.out / scene
            folder.mkdir(parents=True, exist_ok=True)
            for order, frame in enumerate(frames):
                jpeg = example["images"][frame]
                (folder / f"{order:03d}_{frame:05d}.jpg").write_bytes(bytes(jpeg.numpy().tobytes()))
            written += 1
            print(f"{scene}: frames {frames}")
    print(f"wrote {written} scenes to {args.out}")


if __name__ == "__main__":
    main()
