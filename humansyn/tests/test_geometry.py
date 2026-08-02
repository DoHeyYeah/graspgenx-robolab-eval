from pathlib import Path

import numpy as np
from PIL import Image

from humansyn.anchor.geometry import anchor_hand, camera_table_plane, intersect_table


def camera() -> tuple[np.ndarray, np.ndarray]:
    k = np.array([[100.0, 0.0, 40.0], [0.0, 100.0, 30.0], [0.0, 0.0, 1.0]])
    c2w = np.diag([1.0, -1.0, -1.0, 1.0])
    c2w[:3, 3] = [0.0, 0.0, 1.0]
    return k, c2w


def test_table_intersection() -> None:
    k, c2w = camera()
    point = intersect_table(np.array([40.0, 30.0]), k, camera_table_plane(c2w, 0.0))
    np.testing.assert_allclose(point, [0.0, 0.0, 1.0], atol=1e-8)


def test_synthetic_mesh_anchor_updates_rgb_and_depth(tmp_path: Path) -> None:
    k, c2w = camera()
    vertices = np.array([
        [-0.12, -0.08, 0.80], [0.12, -0.08, 0.80],
        [0.12, 0.08, 0.80], [-0.12, 0.08, 0.80],
    ])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    paths = anchor_hand(
        np.full((60, 80, 3), [170, 130, 90], np.uint8), np.ones((60, 80), np.float32),
        k, c2w, 0.0, np.array([0.2, -0.2, 1.5]), tmp_path,
        vertices=vertices, faces=faces,
    )
    updated = np.load(paths["depth"], allow_pickle=False)
    assert np.isclose(updated, 0.8, atol=1e-5).sum() > 100
    assert np.asarray(Image.open(paths["hand_mask"])).max() == 255

