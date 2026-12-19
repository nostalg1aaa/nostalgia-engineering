"""Two parallel routes, one origin and destination. Demand is in 1000 trips/h."""

from routegraph import Graph
from traffic_fw import assign


def solve(mode):
    return assign(
        Graph(2, [0, 0], [1, 1]),
        [(0, 1)],
        [2],
        [1, 2],
        [1, 100000],
        mode=mode,
        beta=1,
        alpha=1,
        tol=1e-6,
    )


def main():
    totals = {}
    print("Rule     flow A   flow B    vehicle-minutes/h")
    for mode in ("AON", "UE", "SO"):
        result = solve(mode)
        if mode != "AON" and not result["converged"]:
            raise RuntimeError("Unserved trips or unresolved optimality gap")
        x = result["flow"]
        totals[mode] = 1000 * (x @ result["time"])
        print(f"{mode:6s} {x[0]:8.5f} {x[1]:8.5f} {totals[mode]:16.2f}")
    print(f"SO saves {1 - totals['SO'] / totals['UE']:.2%} relative to UE")


if __name__ == "__main__":
    main()
