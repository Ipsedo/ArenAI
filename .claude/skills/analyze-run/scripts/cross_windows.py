"""Every CSV column, mean ± sd per window, before and after a break.

Usage: cross_windows.py <run> --at <index> [--width 15000] [--n 4]
"""

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--at", type=int, required=True)
    parser.add_argument("--width", type=int, default=15000)
    parser.add_argument("--n", type=int, default=4, help="windows on each side")
    args = parser.parse_args()

    d = pd.read_csv(Path(args.run) / "metrics.csv", sep=";")
    d = d[d["index"] > 0]
    edges = [args.at + k * args.width for k in range(-args.n, args.n + 1)]
    windows = pd.cut(d["index"], edges)
    g = d.drop(columns="index").groupby(windows, observed=True)
    mean, sd = g.mean().T, g.std().T
    table = mean.map(lambda v: f"{v:.4g}") + " ± " + sd.map(lambda v: f"{v:.2g}")
    table.columns = [f"{int(c.left / 1000)}-{int(c.right / 1000)}k" for c in mean.columns]
    table.loc["rows"] = list(g.size().astype(str))
    print(f"break at {args.at}, windows of {args.width}")
    print(table.to_string())


if __name__ == "__main__":
    main()
