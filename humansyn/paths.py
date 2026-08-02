"""Repository-local paths shared by all HumanSyn stages."""

from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
CHECKPOINT_ROOT = REPO_ROOT / "thirdpairty" / "checkpoints"


def require_checkpoint(relative_path: str) -> Path:
    """Resolve a checkpoint while rejecting missing or broken symlinks."""

    path = CHECKPOINT_ROOT / relative_path
    if not path.exists():
        raise FileNotFoundError(
            f"checkpoint is missing: {path}; run `python -m humansyn.setup_checkpoints`"
        )
    return path.resolve()

