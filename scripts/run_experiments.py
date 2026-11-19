#!/usr/bin/env python3
"""Run the MELC melanoma cell classification benchmark pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from melc_graph.config import load_config
from melc_graph.pipeline import run_benchmark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MELC graph classification experiments.")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "default.yaml",
        help="Path to YAML experiment config.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional directory with saved .npz patient stacks. Generates dummy arrays if omitted.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override GRAND training epochs.")
    parser.add_argument("--image-size", type=int, default=None, help="Override dummy image size.")
    parser.add_argument("--cells-per-sample", type=int, default=None, help="Override dummy cells.")
    parser.add_argument("--hpo", action="store_true", help="Enable Bayesian HPO on GRAND.")
    parser.add_argument("--device", type=str, default=None, help="Torch device (cpu or cuda).")
    parser.add_argument("--output-csv", type=Path, default=None, help="Optional CSV output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.epochs is not None:
        cfg.grand.epochs = args.epochs
    if args.image_size is not None:
        cfg.dataset.image_size = args.image_size
    if args.cells_per_sample is not None:
        cfg.dataset.cells_per_sample = args.cells_per_sample
    if args.hpo:
        cfg.hpo.enabled = True

    results = run_benchmark(cfg, data_dir=args.data_dir, device=args.device)
    print("\nExperiment summary (placeholder data):")
    print(results.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.output_csv, index=False)
        print(f"\nSaved summary table to {args.output_csv}")


if __name__ == "__main__":
    main()
