"""Rebuild the baseline comparison from synthetic observations only."""
import argparse
import csv
from pathlib import Path

import numpy as np

from forward import basis, fit_shape, geometry, grid, problem_matrix, summaries
from synthetic import ANCHOR_V, ANCHOR_X, SCENARIOS, simulate

X, V = grid()
K = basis(X, V)
DESIGN = np.vstack((K.reshape(-1, 4), basis(ANCHOR_X, ANCHOR_V)))
PLANE = np.vstack((geometry(X, V).reshape(-1, 3), geometry(ANCHOR_X, ANCHOR_V)))
REFERENCE = np.arange(len(DESIGN)) >= X.size
MODELS = {"uniform": "uniform", "single": "single", "mixture": "undirected",
          "direction": "direction", "ridge": "direction"}


def estimate(raw, anchors, model):
    """Only the surface readings and six protected references enter each fit."""
    kind = MODELS[model]
    coefficients = []
    for tread, refs in zip(raw, anchors, strict=True):
        z = np.r_[tread.ravel(), refs]
        coef, _, _ = fit_shape(DESIGN, PLANE, z, REFERENCE, kind, model == "ridge")
        coefficients.append(coef)
    predicted = np.einsum("vxc,sc->svx", problem_matrix(K, kind), coefficients)
    return predicted, np.asarray(coefficients)


def label(q):
    return "up" if q > .60 else "down" if q < .40 else "balanced"


def evaluate(case):
    meta = case["meta"]
    row = {"case": meta["case"], "scenario": meta["scenario"], "q": meta["q"]}
    for model in MODELS:
        predicted, coef = estimate(case["raw"], case["anchors"], model)
        row["rmse_" + model] = float(np.sqrt(np.mean((predicted-case["depth"])**2)))
        if model == "direction":
            trimmed = np.sort(coef, axis=0)[1:-1].mean(axis=0)
            row["qhat"] = summaries(trimmed)[1]
            row["q_single_step"] = summaries(coef[0])[1]
    return row


def benchmark(n):
    rows = [evaluate(simulate("test", s, i)) for s in range(len(SCENARIOS)) for i in range(n)]
    for model in MODELS:
        print(f'{model:10s} mean RMSE (mm) = {np.mean([r["rmse_"+model] for r in rows]):.6f}')
    for field in ("q_single_step", "qhat"):
        print(f'{field:14s} MAE = {np.mean([abs(r["q"]-r[field]) for r in rows]):.6f}')
    correct = sum(label(r["q"]) == label(r["qhat"]) for r in rows)
    print(f'Direction labels: {correct}/{len(rows)} ({correct/len(rows):.2%})')
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="one flight per scenario")
    parser.add_argument("--csv", type=Path, help="save per-flight scores")
    args = parser.parse_args()
    scores = benchmark(1 if args.quick else 20)
    if args.csv:
        with args.csv.open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(scores[0]))
            writer.writeheader()
            writer.writerows(scores)
