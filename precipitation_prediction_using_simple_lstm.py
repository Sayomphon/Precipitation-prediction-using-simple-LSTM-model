#!/usr/bin/env python3
"""CLI entry point for MODEL_UPDATE_PLAN Phase 0-4.

The filename is retained for backward compatibility. Neural model experiments
(Phase 5 onward) are intentionally not executed by this entry point.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json

from weekly_precipitation import ExperimentConfig, run_phase_0_4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the weekly precipitation panel pipeline for Phase 0-4 only."
    )
    parser.add_argument("--data", default="data.csv", help="Path to the weekly CSV dataset")
    parser.add_argument("--output", default=None, help="Artifact output directory")
    parser.add_argument("--experiment-id", default="BASE-001", help="PREFIX-NNN run name")
    parser.add_argument("--lookback-weeks", type=int, default=8)
    parser.add_argument("--bootstrap-iterations", type=int, default=500)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = replace(
        ExperimentConfig(),
        experiment_id=args.experiment_id,
        lookback_weeks=args.lookback_weeks,
        bootstrap_iterations=args.bootstrap_iterations,
    )
    summary = run_phase_0_4(args.data, args.output, config)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
