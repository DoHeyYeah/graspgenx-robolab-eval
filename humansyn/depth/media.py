from __future__ import annotations
from collections.abc import Iterator
from pathlib import Path
import cv2
from humansyn.depth.contracts import Frame
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}
def _read_rgb(path: Path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None: raise RuntimeError(f"failed to decode image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
def image_paths(directory: Path, recursive: bool = False) -> list[Path]:
    it = directory.rglob("*") if recursive else directory.glob("*")
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
def probe_source(path: Path, recursive: bool = False) -> dict:
    if path.is_dir():
        paths = image_paths(path, recursive)
        if not paths: raise ValueError(f"no supported images in: {path}")
        return {"kind": "image_directory", "frame_count": len(paths), "fps": None}
    if not path.is_file(): raise FileNotFoundError(path)
    if path.suffix.lower() in IMAGE_EXTENSIONS: return {"kind": "image", "frame_count": 1, "fps": None}
    if path.suffix.lower() not in VIDEO_EXTENSIONS: raise ValueError(f"unsupported extension: {path.suffix}")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened(): raise RuntimeError(f"failed to open video: {path}")
        fps, count = float(cap.get(cv2.CAP_PROP_FPS)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return {"kind": "video", "frame_count": count if count > 0 else None, "fps": fps if fps > 0 else None}
    finally: cap.release()
def iter_frames(path: Path, *, recursive=False, start_frame=0, frame_step=1, max_frames=None) -> Iterator[Frame]:
    if start_frame < 0 or frame_step < 1 or (max_frames is not None and max_frames < 1): raise ValueError("invalid frame selection")
    if path.is_dir() or path.suffix.lower() in IMAGE_EXTENSIONS:
        paths = image_paths(path, recursive) if path.is_dir() else [path]
        yielded = 0
        for index, image_path in enumerate(paths):
            if index < start_frame or (index - start_frame) % frame_step: continue
            yield Frame(_read_rgb(image_path), image_path, index)
            yielded += 1
            if max_frames is not None and yielded >= max_frames: break
        return
    cap = cv2.VideoCapture(str(path)); fps = float(cap.get(cv2.CAP_PROP_FPS)); index = yielded = 0
    if not cap.isOpened(): raise RuntimeError(f"failed to open video: {path}")
    try:
        while True:
            ok, bgr = cap.read()
            if not ok: break
            if index >= start_frame and (index - start_frame) % frame_step == 0:
                yield Frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), path, index, index / fps if fps > 0 else None)
                yielded += 1
                if max_frames is not None and yielded >= max_frames: break
            index += 1
    finally: cap.release()
