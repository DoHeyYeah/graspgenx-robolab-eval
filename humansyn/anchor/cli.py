from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .geometry import anchor_hand


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Anchor one MANO hand in calibrated RGB-D")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--depth", type=Path, required=True)
    parser.add_argument("--intrinsics", type=Path, required=True)
    parser.add_argument("--extrinsics", type=Path, required=True, help="camera-to-world 4x4")
    parser.add_argument("--table-height", type=float, required=True)
    parser.add_argument("--light-position", type=float, nargs=3, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--side", choices=("left", "right"), default="right")
    parser.add_argument("--wrist-pixel", type=float, nargs=2)
    parser.add_argument("--finger-pixel", type=float, nargs=2)
    args = parser.parse_args(argv)
    paths = anchor_hand(
        np.asarray(Image.open(args.image).convert("RGB")),
        np.load(args.depth, allow_pickle=False),
        np.load(args.intrinsics, allow_pickle=False),
        np.load(args.extrinsics, allow_pickle=False),
        args.table_height,
        np.asarray(args.light_position),
        args.output_dir,
        side=args.side,
        wrist_pixel=tuple(args.wrist_pixel) if args.wrist_pixel else None,
        finger_pixel=tuple(args.finger_pixel) if args.finger_pixel else None,
    )
    print(paths["manifest"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
