#!/usr/bin/env python3
"""Calibrate VDA relative depth to metric camera-z for a complete sequence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
from PIL import Image


from humansyn.hawor_backend.depth_mano.calibration import (
    InvalidCalibrationError,
    fit_inverse_depth,
)
from humansyn.hawor_backend.depth_mano.sequence import DepthSequence


def load_reference(path: Path, frame: int) -> np.ndarray:
    value = np.load(path, allow_pickle=False)
    if value.ndim == 3:
        value = value[frame]
    if value.ndim != 2:
        raise ValueError(f"metric reference must be HxW or TxHxW, got {value.shape}")
    return np.asarray(value, dtype=np.float32)


def load_mask(path: Path, expected_shape: tuple[int, int]) -> np.ndarray:
    if path.suffix.casefold() == ".npy":
        value = np.load(path, allow_pickle=False)
    else:
        value = np.asarray(Image.open(path))
        if value.ndim == 3:
            value = value[:, :, 3] if value.shape[2] == 4 else np.max(value, axis=2)
    value = np.asarray(value).squeeze()
    if value.shape != expected_shape:
        raise ValueError(
            f"calibration mask {path} has shape {value.shape}; "
            f"expected {expected_shape}"
        )
    return value > 0


def calibration_mask(
    mode: str,
    shape: tuple[int, int],
    masks: list[Path],
) -> tuple[np.ndarray, list[str]]:
    if mode == "full-image":
        if masks:
            raise ValueError("--mask is not accepted in full-image mode")
        return np.ones(shape, dtype=bool), []
    if not masks:
        raise ValueError("mask-union mode requires at least one --mask")
    union = np.zeros(shape, dtype=bool)
    sources = []
    for path in masks:
        resolved = path.expanduser().resolve()
        union |= load_mask(resolved, shape)
        sources.append(str(resolved))
    return union, sources


def calibrate_sequence(
    *,
    relative_manifest: Path,
    metric_reference: Path,
    output_dir: Path,
    mode: str,
    masks: list[Path],
    reference_frame: int = 0,
    min_valid_pixels: int = 100,
    robust_iterations: int = 5,
    min_depth_m: float = 0.05,
    max_depth_m: float = 10.0,
    overwrite: bool = False,
    invalid_fit_fallback: str = "full-image",
) -> Path:
    sequence = DepthSequence(relative_manifest)
    if sequence.depth_type != "relative":
        raise ValueError(
            f"calibration input must be relative depth, got {sequence.depth_type}"
        )
    if not 0 <= reference_frame < len(sequence):
        raise IndexError(
            f"reference frame {reference_frame} outside sequence of {len(sequence)}"
        )
    metric = load_reference(metric_reference, reference_frame)
    relative = sequence[reference_frame]
    if metric.shape != relative.shape:
        raise ValueError(
            f"metric/relative reference shapes differ: {metric.shape} vs "
            f"{relative.shape}"
        )
    fit_mask, mask_sources = calibration_mask(mode, metric.shape, masks)
    if invalid_fit_fallback not in ("full-image", "error"):
        raise ValueError(
            "invalid_fit_fallback must be 'full-image' or 'error'"
        )
    valid_reference = (
        np.isfinite(relative)
        & np.isfinite(metric)
        & (relative > 0)
        & (metric >= min_depth_m)
        & (metric <= max_depth_m)
    )
    requested_fit_pixels = int((fit_mask & valid_reference).sum())
    effective_fit_mode = mode
    fallback_record = None
    try:
        calibration, valid, metrics = fit_inverse_depth(
            relative, metric, fit_mask,
            min_depth_m=min_depth_m, max_depth_m=max_depth_m,
            robust_iterations=robust_iterations,
            min_valid_pixels=min_valid_pixels,
        )
    except InvalidCalibrationError as error:
        if mode != "mask-union" or invalid_fit_fallback == "error":
            raise
        effective_fit_mode = "full-image"
        fallback_record = {
            "reason": "mask-union produced a non-positive inverse-depth slope",
            "failed_a": error.a,
            "failed_b": error.b,
            "requested_fit_pixels": requested_fit_pixels,
        }
        print(
            "[warn] mask-union inverse-depth fit was physically invalid "
            f"(a={error.a}, b={error.b}); retrying with full-image valid depth",
            flush=True,
        )
        calibration, valid, metrics = fit_inverse_depth(
            relative, metric, np.ones(metric.shape, dtype=bool),
            min_depth_m=min_depth_m, max_depth_m=max_depth_m,
            robust_iterations=robust_iterations,
            min_valid_pixels=min_valid_pixels,
        )

    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"calibrated depth output already exists: {output_dir}; "
                "pass --overwrite"
            )
        if output_dir.is_symlink() or not output_dir.is_dir():
            raise ValueError(f"refusing to clear non-directory output: {output_dir}")
        shutil.rmtree(output_dir)
    frame_dir = output_dir / "depth_npy"
    frame_dir.mkdir(parents=True)
    records: list[dict[str, Any]] = []
    source_records = (
        sequence.records if sequence.records is not None else [{}] * len(sequence)
    )
    for index in range(len(sequence)):
        depth = calibration.apply(sequence[index])
        name = f"{index:06d}.npy"
        np.save(frame_dir / name, depth, allow_pickle=False)
        source = source_records[index]
        positive = depth[depth > 0]
        records.append(
            {
                "output_index": index,
                "source_index": int(sequence.source_indices[index]),
                "source_name": source.get("source_name", f"{index:06d}"),
                "timestamp_sec": source.get("timestamp_sec"),
                "depth_npy": f"depth_npy/{name}",
                "shape": list(depth.shape),
                "depth_type": "metric",
                "valid_pixels": int(positive.size),
                "valid_min": float(positive.min()) if positive.size else None,
                "valid_max": float(positive.max()) if positive.size else None,
            }
        )
    calibration_record = {
        **calibration.to_dict(),
        "mode": mode,
        "effective_fit_mode": effective_fit_mode,
        "invalid_fit_fallback": invalid_fit_fallback,
        "fallback": fallback_record,
        "reference_frame": reference_frame,
        "metric_reference": str(metric_reference.expanduser().resolve()),
        "mask_sources": mask_sources,
        "fit_pixels": int(valid.sum()),
        "metrics": metrics,
    }
    (output_dir / "depth_calibration.json").write_text(
        json.dumps(calibration_record, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": 1,
        "input": str(relative_manifest.expanduser().resolve()),
        "source": {"kind": "calibrated_sequence"},
        "selection": {"reference_frame": reference_frame},
        "model": {
            "backend": "video-depth-anything-calibrated",
            "depth_type": "metric",
            "unit": "metre",
            "representation": "camera_z",
            "source_backend": "video-depth-anything",
            "calibration": calibration_record,
        },
        "output_frame_count": len(records),
        "frames": records,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("relative_manifest", type=Path)
    parser.add_argument("metric_reference", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--mode", choices=("full-image", "mask-union"), required=True
    )
    parser.add_argument("--mask", type=Path, action="append", default=[])
    parser.add_argument("--reference-frame", type=int, default=0)
    parser.add_argument("--min-valid-pixels", type=int, default=100)
    parser.add_argument("--robust-iterations", type=int, default=5)
    parser.add_argument("--min-depth", type=float, default=0.05)
    parser.add_argument("--max-depth", type=float, default=10.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--invalid-fit-fallback",
        choices=("full-image", "error"),
        default="full-image",
        help="fallback used only when mask-union yields a non-positive slope",
    )
    args = parser.parse_args(argv)
    manifest = calibrate_sequence(
        relative_manifest=args.relative_manifest,
        metric_reference=args.metric_reference,
        output_dir=args.output_dir,
        mode=args.mode,
        masks=args.mask,
        reference_frame=args.reference_frame,
        min_valid_pixels=args.min_valid_pixels,
        robust_iterations=args.robust_iterations,
        min_depth_m=args.min_depth,
        max_depth_m=args.max_depth,
        overwrite=args.overwrite,
        invalid_fit_fallback=args.invalid_fit_fallback,
    )
    print(f"calibrated depth manifest: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

