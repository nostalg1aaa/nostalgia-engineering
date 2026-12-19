"""Paired re-analysis of archived per-system prediction errors."""

import csv
from pathlib import Path

import numpy as np


def load_scores(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = list(reader)
    if [int(row["system"]) for row in rows] != list(range(96)):
        raise ValueError("Expected one ordered row for each held-out system")
    scores = {}
    for name in ("EmpiricalBayes", "GRU", "Transformer"):
        seeds = [-1] if name == "EmpiricalBayes" else [201, 203, 207, 211, 223]
        keys = [f"{name}_{seed}" for seed in seeds]
        if not all(columns.count(key) == 1 for key in keys):
            raise ValueError("Missing or duplicated seed")
        array = np.array([[float(row[k]) for row in rows] for k in keys])
        if not np.isfinite(array).all() or (array < 0).any():
            raise ValueError("Expected finite, nonnegative errors")
        scores[name] = array
    return scores


def paired_effect(a, b, draws=5000):
    """Resample the same seeds and systems for both models on every draw."""
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("Need two aligned seed by system matrices")
    rng = np.random.default_rng(12517)
    seeds, systems = a.shape
    seed_ids = rng.integers(seeds, size=(draws, seeds))
    system_ids = rng.integers(systems, size=(draws, systems))

    def sample(x):
        return (x**2)[seed_ids[:, :, None], system_ids[:, None, :]].mean(axis=(1, 2))

    relative = 1 - np.sqrt(sample(a) / sample(b))
    return 1 - np.sqrt(np.mean(a**2) / np.mean(b**2)), np.quantile(
        relative, [0.025, 0.975]
    )


def main():
    scores = load_scores(Path(__file__).with_name("scores.csv"))
    print("Model             pooled NRMSE    mean of seed maxima")
    for name, arr in scores.items():
        print(
            f"{name:16s} {np.sqrt(np.mean(arr**2)):12.6f} {arr.max(axis=1).mean():22.6f}"
        )
    effect, (low, high) = paired_effect(scores["GRU"], scores["Transformer"])
    print(
        f"GRU error reduction vs Transformer: {effect:.2%} (95% CI {low:.2%} to {high:.2%})"
    )


if __name__ == "__main__":
    main()
