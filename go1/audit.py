"""Validate branch coverage and compare online rules at identical phase offsets."""

import argparse
import csv
import math
from collections import defaultdict
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = ("nominal", "slow", "lateral", "both")
FORCES = (0, -150, 150)
PHASES = {"prior": range(85, 121, 5), "heldout": range(87, 123, 5)}
KEYS = {
    (split, cycle, force)
    for split, cycles in PHASES.items()
    for cycle in cycles
    for force in FORCES
}
LIBRARY = set(product([0.0, 0.15, 0.30], [-0.2, -0.1, 0.0, 0.1, 0.2], [8, 16]))
ONLINE = {
    "nominal": (0.3, 0.0, 0),
    "slow": (0.15, 0.0, 20),
    "lateral": (0.3, None, 20),
    "both": (0.15, None, 20),
}


def read(path):
    with Path(path).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def success(row, distance=0.3):
    z, up, dx = (float(row[k]) for k in ("min_z", "min_up_z", "dx"))
    if not all(map(math.isfinite, (z, up, dx))):
        raise ValueError("Non-finite observation")
    return int(z > 0.14 and up > 0.50 and dx >= distance)


def key(row):
    return row["split"], int(row["cycle"]), int(row["force"])


def summarize(rows):
    groups = defaultdict(dict)
    for row in rows:
        method = row["method"]
        config = (
            float(row["vx_set"]),
            float(row["vy_set"]) if row["vy_set"] not in (None, "") else None,
            int(row["hold_ticks"]),
        )
        group = groups[key(row)]
        if (method == "library" and config not in LIBRARY) or (
            method != "library" and ONLINE.get(method) != config
        ):
            raise ValueError("Unknown command")
        label = config if method == "library" else method
        if label in group or int(row["success"]) != success(row):
            raise ValueError("Duplicate command or inconsistent outcome")
        group[label] = success(row)
    if set(groups) != KEYS:
        raise ValueError("Missing or unexpected snapshots")
    results = []
    for (split, cycle, force), group in groups.items():
        if set(group) != set(METHODS) | LIBRARY:
            raise ValueError("Incomplete command grid")
        count = sum(group[k] for k in LIBRARY)
        results.append(
            dict(
                split=split,
                cycle=cycle,
                force=force,
                **{m: group[m] for m in METHODS},
                library_count=count,
            )
        )
    return results


def evaluate(rows):
    paired = {key(r): r for r in rows}
    if len(rows) != len(KEYS) or set(paired) != KEYS:
        raise ValueError("Expected exactly 48 groups")
    extra = []
    print("split      force   nominal slow lateral both | hindsight")
    for split, cycles in PHASES.items():
        for force in FORCES:
            counts = [0] * 5
            for cycle in cycles:
                row = paired[split, cycle, force]
                flags = [int(row[m]) for m in METHODS]
                n = int(row["library_count"])
                if set(flags) - {0, 1} or not 0 <= n <= 30:
                    raise ValueError("Invalid score")
                if split == "heldout" and force and not any(flags) and n:
                    extra.append((cycle, force))
                counts = [a + b for a, b in zip(counts, flags + [int(n > 0)])]
            print(
                f"{split:9s} {force:5d}  {counts[0]:7d} {counts[1]:4d} {counts[2]:7d} {counts[3]:4d} | {counts[4]:9d}"
            )
    print("Extra held-out successes from hindsight only:", extra)
    return extra


def verify_online(rows, paired):
    online = {(key(r), r["method"]): success(r) for r in rows}
    expected = {
        (key(r), m): int(r[m])
        for r in paired
        for m in METHODS
        if r["split"] == "heldout"
    }
    if online != expected or len(online) != len(rows):
        raise ValueError("Online detail differs from paired summary")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "rerun", nargs="?", type=Path, help="Optional 1,632-row simulation CSV"
    )
    args = parser.parse_args()
    archived = read(HERE / "paired.csv")
    verify_online(read(HERE / "heldout.csv"), archived)
    if args.rerun:
        actual = summarize(read(args.rerun))
        evaluate(actual)

        def index(rows):
            return {
                key(r): [int(r[m]) for m in (*METHODS, "library_count")] for r in rows
            }

        if index(actual) != index(archived):
            raise SystemExit("Rerun differs from archived counts or online outcomes")
        print("All 48 online outcome vectors and library counts match.")
    else:
        evaluate(archived)
