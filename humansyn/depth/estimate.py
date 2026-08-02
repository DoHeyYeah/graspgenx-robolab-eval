from __future__ import annotations

import argparse
from pathlib import Path

from humansyn.depth.backends import VideoDepthAnythingBackend
from humansyn.depth.pipeline import estimate_source


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Temporal relative depth with copied VDA")
    parser.add_argument("video", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--process-res", type=int, default=518)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    kwargs = {"device": args.device, "process_res": args.process_res}
    if args.checkpoint is not None:
        kwargs["checkpoint"] = args.checkpoint
    manifest = estimate_source(
        VideoDepthAnythingBackend(**kwargs), args.video, args.output_dir,
        overwrite=args.overwrite, save_depth_png=False, save_visualization=False,
    )
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
