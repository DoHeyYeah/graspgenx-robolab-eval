"""Create a tiny calibrated overhead RGB-D tabletop example."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def make_case(output: Path) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    width, height = 160, 96
    image = Image.new("RGB", (width, height), (174, 139, 101))
    draw = ImageDraw.Draw(image)
    draw.rectangle((54, 30, 91, 61), fill=(82, 122, 156), outline=(40, 60, 80), width=2)
    image.save(output / "frame0.png")
    np.save(output / "depth0.npy", np.ones((height, width), np.float32), allow_pickle=False)
    np.save(
        output / "intrinsics.npy",
        np.array([[130.0, 0.0, width / 2], [0.0, 130.0, height / 2], [0.0, 0.0, 1.0]], np.float32),
        allow_pickle=False,
    )
    # Overhead OpenCV camera at world z=1 m, looking toward world -z.
    camera_to_world = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
    camera_to_world[:3, 3] = [0.0, 0.0, 1.0]
    np.save(output / "camera_to_world.npy", camera_to_world, allow_pickle=False)
    (output / "instruction.txt").write_text("move the blue block to the left\n", encoding="utf-8")
    (output / "README.md").write_text(
        "Synthetic 160x96 tabletop fixture. table-height=0.0, light-position=(0.2,-0.2,1.5).\n",
        encoding="utf-8",
    )
    return output


if __name__ == "__main__":
    print(make_case(Path(__file__).resolve().parent / "basic_case"))

