"""Weekly precipitation panel forecasting foundation (MODEL_UPDATE_PLAN Phase 0-4)."""

from .config import ExperimentConfig
from .pipeline import run_phase_0_4

__all__ = ["ExperimentConfig", "run_phase_0_4"]
