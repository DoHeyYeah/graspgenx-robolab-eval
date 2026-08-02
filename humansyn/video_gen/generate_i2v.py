#!/usr/bin/env python3
"""Generate an image-conditioned manipulation video with Wan2.2-I2V-A14B."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = SCRIPT_DIR / "i2v_config.yaml"
DEFAULT_MP4_WRITER = "imageio"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Wan2.2 14B image-to-video generation for desktop manipulation."
    )
    parser.add_argument("--image", type=Path, required=True, help="Input first-frame image.")
    parser.add_argument("--instruction", required=True, help="Action performed by the hand.")
    parser.add_argument("--output", type=Path, required=True, help="Output MP4 path.")
    parser.add_argument("--caption", default=None, help="Optional scene caption.")
    parser.add_argument(
        "--augmented-description",
        default=None,
        help="Optional object-state transition description.",
    )
    parser.add_argument("--hand", choices=("right", "left"), default="right")
    parser.add_argument("--legacy-mirror-left", action="store_true", help="mirror frames for legacy right-hand-only inputs")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--diffsynth-root", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--num-frames", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument(
        "--mp4-writer",
        choices=("imageio",),
        default=DEFAULT_MP4_WRITER,
        help="MP4 serialization backend; imageio is the HumanSyn default.",
    )
    parser.add_argument("--cfg-scale", type=float, default=None)
    parser.add_argument("--sigma-shift", type=float, default=None)
    parser.add_argument("--switch-dit-boundary", type=float, default=None)
    parser.add_argument(
        "--vram-limit-gb",
        type=float,
        default=None,
        help=(
            "enable DiffSynth dynamic disk/layer offload and limit resident "
            "model VRAM; unset keeps the normal full-VRAM path"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print the resolved prompt/config without loading the model.",
    )
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required: pip install pyyaml") from exc

    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return config


def resolve_path(value: str | Path, relative_to: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = relative_to / path
    return path.resolve()


def build_video_prompt(
    instruction: str,
    caption: str | None = None,
    augmented_description: str | None = None,
    hand: str = "right",
) -> str:
    """Build the I2V prompt used by the referenced synthetic-data pipeline."""
    entry_corner = "bottom-right" if hand == "right" else "bottom-left"
    parts: list[str] = [
        (
            "4K high-definition locked-off shot captured by a rigidly mounted "
            "overhead camera. The camera is physically fixed and remains "
            "completely stationary for the entire video. The viewpoint, framing, "
            "focal length, perspective, table boundaries, background, and every "
            "non-manipulated object remain at exactly the same pixel positions in "
            "every frame."
        ),
        (
            "There is no camera pan, tilt, roll, zoom, dolly, orbit, shake, "
            "reframing, perspective change, or global background motion."
        ),
    ]
    if caption:
        parts.append(f"The fixed scene contains: {caption.strip()}")

    hand_upper = hand.upper()
    instruction_text = instruction.strip().rstrip(".")
    parts.append(
        f"Only the human {hand} hand and the objects directly manipulated by it "
        f"are allowed to move. The {hand} hand enters from the {entry_corner} "
        "corner of the frame."
    )
    parts.append(
        f"A person's {hand_upper} hand performs the following action in the frame: "
        f"{instruction_text}. Only the {hand} hand is used to complete this task."
    )
    if augmented_description:
        parts.append(augmented_description.strip())
    parts.append(
        "After the action is completed, the hand stops with no extra movement. "
        "The locked camera, background, table boundaries, and all non-manipulated "
        "objects remain perfectly stationary before, during, and after the action."
    )
    return " ".join(parts)


def apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> None:
    video = config.setdefault("video", {})
    overrides = {
        "seed": args.seed,
        "video_steps": args.steps,
        "video_height": args.height,
        "video_width": args.width,
        "num_frames": args.num_frames,
        "fps": args.fps,
        "video_cfg_scale": args.cfg_scale,
        "video_sigma_shift": args.sigma_shift,
        "video_switch_dit_boundary": args.switch_dit_boundary,
    }
    for key, value in overrides.items():
        if value is not None:
            video[key] = value


def validate_video_config(video: dict[str, Any]) -> None:
    required = (
        "video_steps",
        "video_height",
        "video_width",
        "video_cfg_scale",
        "video_sigma_shift",
        "video_switch_dit_boundary",
        "num_frames",
        "fps",
        "seed",
    )
    missing = [key for key in required if key not in video]
    if missing:
        raise ValueError(f"Missing video config keys: {', '.join(missing)}")
    if video["num_frames"] < 1 or (video["num_frames"] - 1) % 4 != 0:
        raise ValueError("num_frames must satisfy 4n+1 (for example, 81).")
    if min(video["video_height"], video["video_width"], video["fps"]) <= 0:
        raise ValueError("height, width, and fps must be positive.")


def save_mp4_imageio(
    frames: list[Any],
    output_path: Path,
    *,
    fps: int,
    width: int,
    height: int,
) -> None:
    """Write RGB PIL/array frames to H.264 MP4 through imageio/PyAV."""
    try:
        import av  # noqa: F401 - validates the imageio PyAV dependency
        import imageio.v3 as imageio
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "imageio and PyAV are required for MP4 output; "
            "install them with `pip install imageio[pyav]`"
        ) from exc

    rgb_frames = []
    for frame in frames:
        if hasattr(frame, "convert"):
            frame = frame.convert("RGB")
        rgb = np.asarray(frame, dtype=np.uint8)
        if rgb.shape != (height, width, 3):
            raise ValueError(f"generated frame has unexpected shape {rgb.shape}")
        rgb_frames.append(rgb)
    if not rgb_frames:
        raise ValueError("cannot write an empty MP4")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(
        output_path,
        np.stack(rgb_frames, axis=0),
        plugin="pyav",
        codec="libx264",
        fps=fps,
    )


def add_diffsynth_to_path(config: dict[str, Any], args: argparse.Namespace) -> None:
    configured = args.diffsynth_root or config.get("model", {}).get("diffsynth_root")
    candidates = []
    if configured:
        candidates.append(resolve_path(configured, args.config.parent))
    candidates.extend(
        [
            SCRIPT_DIR / "third_party" / "DiffSynth-Studio",
            SCRIPT_DIR.parent / "vendor" / "diffsynth_studio",
        ]
    )
    for root in candidates:
        if (root / "diffsynth").is_dir():
            sys.path.insert(0, str(root))
            return


def collect_model_configs(
    model_path: Path,
    model_config_cls: type,
    *,
    vram_config: dict[str, Any] | None = None,
) -> list[Any]:
    def files(pattern: str) -> list[Path]:
        return sorted(
            path
            for path in model_path.glob(pattern)
            if path.is_file()
            and ".cache" not in path.parts
            and path.stat().st_size > 1024 * 1024
        )

    configs = []
    groups = (
        files("high_noise_model/diffusion_pytorch_model*.safetensors"),
        files("low_noise_model/diffusion_pytorch_model*.safetensors"),
    )
    for group in groups:
        if not group:
            continue
        paths = [str(path) for path in group]
        configs.append(
            model_config_cls(
                path=paths if len(paths) > 1 else paths[0],
                **(vram_config or {}),
            )
        )

    component_patterns = (
        "**/models_t5_umt5-xxl-enc-bf16.*",
        "**/models_clip_open-clip-xlm-roberta-large-vit-huge-14.*",
        "**/Wan2.1_VAE.*",
        "**/Wan2.2_VAE.*",
    )
    seen: set[Path] = set()
    for pattern in component_patterns:
        for path in files(pattern):
            resolved = path.resolve()
            if resolved not in seen:
                configs.append(
                    model_config_cls(path=str(path), **(vram_config or {}))
                )
                seen.add(resolved)
                break

    if len(configs) < 4:
        raise FileNotFoundError(
            f"Wan2.2 components were not fully discovered under {model_path}. "
            "Check that the Hugging Face snapshot download completed."
        )
    return configs


def load_pipeline(
    config: dict[str, Any],
    model_path: Path,
    args: argparse.Namespace,
) -> Any:
    add_diffsynth_to_path(config, args)
    try:
        import torch
        from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
    except ImportError as exc:
        raise RuntimeError(
            "DiffSynth-Studio is required. Clone/install it, or pass "
            "--diffsynth-root /path/to/DiffSynth-Studio."
        ) from exc

    model = config["model"]
    dtype_name = model.get("torch_dtype", "bfloat16")
    dtype = getattr(torch, dtype_name, None)
    if dtype is None:
        raise ValueError(f"Unsupported torch dtype: {dtype_name}")

    tokenizer_path = model_path / "google" / "umt5-xxl"
    if not tokenizer_path.is_dir():
        tokenizer_path = model_path / "tokenizer"
    tokenizer_config = (
        ModelConfig(path=str(tokenizer_path)) if tokenizer_path.is_dir() else None
    )
    vram_config = None
    if args.vram_limit_gb is not None:
        if args.vram_limit_gb <= 0:
            raise ValueError("--vram-limit-gb must be positive")
        vram_config = {
            "offload_dtype": "disk",
            "offload_device": "disk",
            "onload_dtype": dtype,
            "onload_device": "cpu",
            "preparing_dtype": dtype,
            "preparing_device": "cuda",
            "computation_dtype": dtype,
            "computation_device": "cuda",
        }
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=dtype,
        device=model.get("device", "cuda"),
        model_configs=collect_model_configs(
            model_path, ModelConfig, vram_config=vram_config
        ),
        tokenizer_config=tokenizer_config,
        vram_limit=args.vram_limit_gb,
    )

    high_lora = model.get("high_noise_lora")
    low_lora = model.get("low_noise_lora")
    if high_lora:
        pipe.load_lora(
            pipe.dit,
            ModelConfig(path=str(resolve_path(high_lora, args.config.parent))),
            alpha=1.0,
        )
    if low_lora:
        pipe.load_lora(
            pipe.dit2,
            ModelConfig(path=str(resolve_path(low_lora, args.config.parent))),
            alpha=1.0,
        )
    return pipe


def main() -> None:
    args = parse_args()
    args.config = args.config.expanduser().resolve()
    config = load_yaml(args.config)
    apply_overrides(config, args)
    validate_video_config(config["video"])

    model_cfg = config.setdefault("model", {})
    checkpoint_value = args.checkpoint or model_cfg.get("checkpoint_path")
    if not checkpoint_value:
        raise ValueError("Set model.checkpoint_path or pass --checkpoint.")
    model_path = resolve_path(checkpoint_value, args.config.parent)
    image_path = args.image.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    prompt = build_video_prompt(
        args.instruction,
        caption=args.caption,
        augmented_description=args.augmented_description,
        hand=args.hand,
    )

    if not image_path.is_file():
        raise FileNotFoundError(f"Input image does not exist: {image_path}")
    if not model_path.is_dir() and not args.dry_run:
        raise FileNotFoundError(f"Checkpoint directory does not exist: {model_path}")

    resolved_loras = {}
    for key in ("high_noise_lora", "low_noise_lora"):
        value = model_cfg.get(key)
        if value:
            path = resolve_path(value, args.config.parent)
            if not path.is_file() and not args.dry_run:
                raise FileNotFoundError(f"Configured {key} does not exist: {path}")
            resolved_loras[key] = path

    video_cfg = config["video"]
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logging.info("Prompt: %s", prompt)
    logging.info("Checkpoint: %s", model_path)
    for key, path in resolved_loras.items():
        logging.info("%s: %s", key, path)
    logging.info("Video config: %s", video_cfg)
    if video_cfg["video_steps"] <= 4 and not (
        model_cfg.get("high_noise_lora") and model_cfg.get("low_noise_lora")
    ):
        logging.warning(
            "4-step inference is intended for the optional LightX2V LoRAs; "
            "base-model quality may be lower without them."
        )
    if args.dry_run:
        return

    from PIL import Image, ImageOps

    pipe = load_pipeline(config, model_path, args)
    import torch
    input_image = Image.open(image_path).convert("RGB").resize(
        (video_cfg["video_width"], video_cfg["video_height"])
    )
    with torch.inference_mode():
        frames = pipe(
            prompt=prompt,
            negative_prompt=config.get("negative_prompt", ""),
            seed=video_cfg["seed"],
            input_image=input_image,
            num_inference_steps=video_cfg["video_steps"],
            height=video_cfg["video_height"],
            width=video_cfg["video_width"],
            num_frames=video_cfg["num_frames"],
            cfg_scale=video_cfg["video_cfg_scale"],
            sigma_shift=video_cfg["video_sigma_shift"],
            switch_DiT_boundary=video_cfg["video_switch_dit_boundary"],
            tiled=video_cfg.get("tiled", True),
        )
    if args.hand == "left" and args.legacy_mirror_left:
        frames = [ImageOps.mirror(frame) for frame in frames]
    if args.mp4_writer != DEFAULT_MP4_WRITER:
        raise ValueError(f"unsupported MP4 writer: {args.mp4_writer}")
    save_mp4_imageio(
        frames,
        output_path,
        fps=video_cfg["fps"],
        width=video_cfg["video_width"],
        height=video_cfg["video_height"],
    )
    logging.info("Saved video to %s", output_path)


if __name__ == "__main__":
    main()
