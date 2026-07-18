"""Reproducibility controls and runtime metadata."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata
import json
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np


TRACKED_PACKAGES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "tensorflow",
    "matplotlib",
    "joblib",
)


def set_global_determinism(seed: int) -> dict[str, Any]:
    """Seed Python, NumPy and TensorFlow when TensorFlow is available."""

    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
    random.seed(seed)
    np.random.seed(seed)

    tensorflow_available = False
    tensorflow_determinism_enabled = False
    try:
        import tensorflow as tf  # type: ignore

        tensorflow_available = True
        tf.keras.utils.set_random_seed(seed)
        try:
            tf.config.experimental.enable_op_determinism()
            tensorflow_determinism_enabled = True
        except (AttributeError, RuntimeError):
            tensorflow_determinism_enabled = False
    except ImportError:
        pass

    return {
        "seed": seed,
        "python_hash_seed": os.environ["PYTHONHASHSEED"],
        "tf_deterministic_ops": os.environ["TF_DETERMINISTIC_OPS"],
        "tensorflow_available": tensorflow_available,
        "tensorflow_determinism_enabled": tensorflow_determinism_enabled,
    }


def package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in TRACKED_PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def runtime_metadata(
    determinism: dict[str, Any],
    *,
    started_at: datetime,
    completed_at: datetime | None = None,
) -> dict[str, Any]:
    completed = completed_at or datetime.now(timezone.utc)
    return {
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": completed.isoformat(),
        "duration_seconds": (completed - started_at).total_seconds(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": package_versions(),
        "determinism": determinism,
    }


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
