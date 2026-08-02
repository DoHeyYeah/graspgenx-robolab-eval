from pathlib import Path
from humansyn.depth.contracts import DepthBackend
from humansyn.depth.media import iter_frames, probe_source
from humansyn.depth.output import DepthOutputWriter

def estimate_source(backend: DepthBackend, input_path: Path, output_dir: Path, *, recursive=False, start_frame=0, frame_step=1, max_frames=None, inference_batch_size=None, save_depth_png=True, save_visualization=False, overwrite=False, log_every=10):
    input_path, output_dir = input_path.expanduser().resolve(), output_dir.expanduser().resolve()
    info = probe_source(input_path, recursive)
    writer = DepthOutputWriter(output_dir, save_depth_png=save_depth_png, save_visualization=save_visualization, overwrite=overwrite)
    print(f"Loading backend {backend.name} ...", flush=True); backend.prepare(); records = []
    full_sequence = backend.requires_full_sequence
    if full_sequence and inference_batch_size is not None: raise ValueError("full-sequence backend does not accept inference_batch_size")
    batch_size = None if full_sequence else (inference_batch_size or backend.preferred_batch_size)
    if batch_size is not None and batch_size < 1: raise ValueError("inference_batch_size must be >= 1")
    frames, output_index = [], 0
    source = iter_frames(input_path, recursive=recursive, start_frame=start_frame, frame_step=frame_step, max_frames=max_frames)
    def process_batch(batch):
        nonlocal output_index
        predictions = backend.infer_frames([frame.rgb for frame in batch])
        if len(predictions) != len(batch): raise RuntimeError("backend returned a different number of depths than input frames")
        for frame, pred in zip(batch, predictions):
            if pred.depth_type != backend.depth_type: raise RuntimeError("backend depth_type mismatch")
            records.append(writer.write(output_index, frame, pred)); output_index += 1
            if output_index == 1 or output_index % log_every == 0: print(f"Processed {output_index} frame(s); source index={frame.source_index}", flush=True)
    if full_sequence:
        frames = list(source)
        if not frames: raise RuntimeError("frame selection produced no frames")
        batch_size = len(frames)
        process_batch(frames)
    else:
        for frame in source:
            frames.append(frame)
            if len(frames) == batch_size: process_batch(frames); frames = []
        if frames: process_batch(frames)
    if not records: raise RuntimeError("frame selection produced no frames")
    return writer.write_manifest({"schema_version": 1, "input": str(input_path), "source": info, "selection": {"start_frame": start_frame, "frame_step": frame_step, "max_frames": max_frames, "recursive": recursive}, "inference_batch_size": batch_size, "model": backend.describe(), "output_frame_count": len(records), "frames": records})
