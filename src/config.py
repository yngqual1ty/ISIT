from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
RUNS_DIR = ROOT_DIR / "runs"

DEFAULT_IMAGE_SIZE = 224
DEFAULT_BATCH_SIZE = 16
DEFAULT_EPOCHS = 12
DEFAULT_LR = 3e-4
DEFAULT_VAL_SPLIT = 0.15
DEFAULT_TEST_SPLIT = 0.1
DEFAULT_TOPK = 5
DEFAULT_MODEL_NAME = "efficientnet_b0"


@dataclass(frozen=True)
class DatasetPaths:
    root: Path
    train: Path | None = None
    val: Path | None = None
    test: Path | None = None


def default_checkpoint_path(output_dir: Path | None = None) -> Path:
    base_dir = output_dir or MODELS_DIR
    return base_dir / "best.pt"


def default_classes_path(output_dir: Path | None = None) -> Path:
    base_dir = output_dir or MODELS_DIR
    return base_dir / "classes.json"
