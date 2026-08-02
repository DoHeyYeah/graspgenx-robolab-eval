# HumanSyn: calibrated RGB-D to MANO action

`humansyn` integrates the required logic from `EgoS2/HumanSyn` without runtime
imports from the original tree. Large assets are soft-linked only under
`thirdpairty/checkpoints/`.

## Flow and outputs

The pipeline (1) scales RGB, depth, and OpenCV intrinsics together, (2) places a
MANO+forearm mesh using the supplied extrinsics and world-z tabletop, (3) casts
a shadow from the supplied 3-D world light and updates metric camera-z depth,
(4) generates video with Wan2.2/DiffSynth, (5) estimates VDA relative depth and
fits `1/z = a*d + b` to anchored frame-0 depth, (6) runs improved HaWoR, and
(7) lifts MANO from calibrated depth.

Final outputs are `generated.mp4`, `camera_intrinsics.npy`, metric `depth.npy`,
`human_action.npz`, and `pipeline_manifest.json`. The NPZ preserves the original
left/right `trans`, `rot`, `hand_pose`, `betas`, `pose`, `theta`, `beta`, scalar
`valid`, and per-frame `frame_valid` fields, plus lift provenance.

## Setup and run

```bash
python3 -m humansyn.setup_checkpoints

/share/maochuan/conda_envs/hawor/bin/python -m humansyn.pipeline \
  --image /path/frame0.png \
  --depth /path/depth0.npy \
  --intrinsics /path/intrinsics.npy \
  --extrinsics /path/camera_to_world.npy \
  --extrinsics-convention camera-to-world \
  --table-height 0.72 \
  --light-position 0.3 -0.2 1.8 \
  --instruction "put the red block into the bowl" \
  --output-dir output/humansyn/example \
  --video-python /path/to/wan/python \
  --vda-python /share/maochuan/conda_envs/video_depth_anything/bin/python \
  --hawor-python /share/maochuan/conda_envs/hawor/bin/python \
  --resume
```

Use `--wrist-pixel U V` and `--finger-pixel U V` to control the anchor.
`--stop-after anchor|video|vda|calibrate|hawor|lift` checks one stage. Inputs use
OpenCV camera coordinates, depth is camera-z metres, and table/light values use
world metres. `--extrinsics-convention world-to-camera` is also supported.

Wan2.2-Lightning LoRAs were absent locally, so the default is base Wan2.2 with
40 steps. Add LoRAs to `i2v_config.yaml` only when linked under the checkpoint
tree. `num_frames` must satisfy `4n+1`.

## Example and verification

```bash
/share/maochuan/conda_envs/robocasa/bin/python -m humansyn.examples.make_basic_case
/share/maochuan/conda_envs/robocasa/bin/python -m pytest humansyn/tests -q
```

The CPU suite covers table-ray geometry, light/shadow z-buffer composition,
inverse-depth calibration, MANO lift, and NPZ schema. Integration testing on an
A800 additionally completed real MANO anchoring, VDA inference/calibration,
improved HaWoR, and metric lift with 9/9 valid frames. Wan prompt/config,
checkpoint paths, and the copied DiffSynth import were dry-run verified; the
14B video model is intentionally not loaded by the repository test suite.

Copied HaWoR, DiffSynth, and VDA license files are stored beside their sources.
