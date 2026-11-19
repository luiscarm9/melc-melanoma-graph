#!/usr/bin/env python3
"""Generate and save placeholder MELC patient stacks (.npz) matching the cohort structure."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from melc_graph.config import load_config
from melc_graph.dummy_data import generate_dummy_cohort, save_sample_npz


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate dummy MELC patient arrays.")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "default.yaml",
        help="Path to YAML experiment config.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "dummy_melc",
        help="Directory where per-patient .npz stacks will be written.",
    )
    parser.add_argument("--image-size", type=int, default=None, help="Override image size (px).")
    parser.add_argument("--cells-per-sample", type=int, default=None, help="Override cells/sample.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.image_size is not None:
        cfg.dataset.image_size = args.image_size
    if args.cells_per_sample is not None:
        cfg.dataset.cells_per_sample = args.cells_per_sample

    cohort = generate_dummy_cohort(cfg.dataset, seed=cfg.seed)
    for sample in cohort:
        save_sample_npz(sample, args.output_dir)

    print(
        f"Saved {len(cohort)} placeholder MELC samples "
        f"({cfg.dataset.n_melanoma} melanoma, {cfg.dataset.n_healthy} healthy) "
        f"to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
