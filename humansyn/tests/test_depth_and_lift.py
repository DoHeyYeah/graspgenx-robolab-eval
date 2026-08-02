import json
from pathlib import Path

import numpy as np

from humansyn.action_contract import validate_action_npz
from humansyn.depth.calibrate_sequence import calibrate_sequence
from humansyn.hawor_backend.depth_mano.lift import lift_mano_sequence
from humansyn.hawor_backend.depth_mano.sequence import DepthSequence


def relative_manifest(root: Path, metric: np.ndarray) -> Path:
    frame_dir = root / "depth_npy"
    frame_dir.mkdir(parents=True)
    frames = []
    for index, value in enumerate(metric):
        relative = (1.0 / value - 0.1) / 2.0
        np.save(frame_dir / f"{index:06d}.npy", relative.astype(np.float32), allow_pickle=False)
        frames.append({"output_index": index, "source_index": index,
                       "source_name": f"{index}.png", "depth_npy": f"depth_npy/{index:06d}.npy",
                       "shape": list(value.shape), "depth_type": "relative"})
    manifest = {"schema_version": 1, "model": {"depth_type": "relative"},
                "output_frame_count": len(frames), "frames": frames}
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_vda_inverse_depth_calibration_and_mano_lift(tmp_path: Path) -> None:
    y, x = np.mgrid[:24, :32]
    metric = np.stack([0.8 + 0.002 * x + 0.001 * y,
                       0.9 + 0.002 * x + 0.001 * y]).astype(np.float32)
    rel = relative_manifest(tmp_path / "relative", metric)
    reference = tmp_path / "reference.npy"
    np.save(reference, metric[0], allow_pickle=False)
    calibrated = calibrate_sequence(
        relative_manifest=rel, metric_reference=reference, output_dir=tmp_path / "metric",
        mode="full-image", masks=[], min_valid_pixels=100,
    )
    sequence = DepthSequence(calibrated)
    np.testing.assert_allclose(sequence[0], metric[0], rtol=2e-4, atol=2e-4)

    k = np.array([[100.0, 0.0, 16.0], [0.0, 100.0, 12.0], [0.0, 0.0, 1.0]])
    trans = np.zeros((2, 3), np.float32)
    joints = np.zeros((2, 21, 3), np.float32)
    joints[:, :, 2] = 0.5
    vertices = np.zeros((2, 4, 3), np.float32)
    vertices[:, :, 2] = 0.5
    result = lift_mano_sequence(trans, joints, sequence, k, vertices=vertices)
    assert result.valid.all()
    np.testing.assert_allclose(result.joints[:, 0, 2], metric[:, 12, 16], atol=2e-3)


def test_original_npz_action_contract(tmp_path: Path) -> None:
    count = 3
    payload = {"camera_intrinsics": np.eye(3, dtype=np.float32)}
    for side in ("left", "right"):
        payload.update({
            f"{side}_trans": np.zeros((count, 3), np.float32),
            f"{side}_rot": np.zeros((count, 3), np.float32),
            f"{side}_hand_pose": np.zeros((count, 45), np.float32),
            f"{side}_betas": np.zeros((count, 10), np.float32),
            f"{side}_pose": np.zeros((count, 48), np.float32),
            f"{side}_theta": np.zeros((count, 45), np.float32),
            f"{side}_beta": np.zeros((count, 10), np.float32),
            f"{side}_valid": np.asarray(True),
            f"{side}_frame_valid": np.ones(count, bool),
        })
    path = tmp_path / "human_action.npz"
    np.savez_compressed(path, **payload)
    assert validate_action_npz(path, count) == count
