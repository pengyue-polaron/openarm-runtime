"""Offline Route A stress harness."""

import argparse
import csv

import cv2

from openarm_runtime.control.route_a_sim import CASES, OUT, a, model_for, simulate

__all__ = ["CASES", "OUT", "a", "model_for", "simulate"]

if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args()
    rows = [simulate(c, bool(args.cases)) for c in CASES if not args.cases or c.name in args.cases]
    if not args.cases:
        with (OUT / "sim_results.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
