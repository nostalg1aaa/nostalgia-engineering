"""Build and verify all four simulations in an isolated directory."""
import csv
from math import degrees, isclose, radians, sin, sqrt
from pathlib import Path
import subprocess
import tempfile


def run(directory):
    source = Path(__file__).with_name("main.c").resolve()
    exe = Path(directory) / "arm.exe"
    subprocess.run(["gcc", "-std=c99", "-Wall", "-Wextra", "-Wpedantic",
                    "-Werror", "-O2", str(source), "-o", str(exe), "-lm"], check=True)
    subprocess.run([str(exe)], cwd=directory, check=True)
    traces = {}
    for name in ("A1", "A2", "B1", "B2"):
        with (Path(directory) / (name + ".csv")).open(newline="") as stream:
            rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
        assert len(rows) == 1000
        mass = 1.0 if name[1] == "1" else 1.5
        residual_mass = mass - (name[0] == "B")
        errors = []
        for i, row in enumerate(rows):
            angle = row["angle_rad"]
            command = row["command_torque_Nm"]
            target = radians(30) if i >= 100 else 0
            assert isclose(row["time_s"], i * .005, abs_tol=1e-9)
            assert abs(row["target_rad"] - target) < 1e-9
            assert abs(row["error_rad"] - (target - angle)) < 2e-9
            assert row["applied_torque_Nm"] == min(5, max(-5, command))
            assert row["saturated"] == (abs(command) > 5)
            errors.append(degrees(target - angle))
        # At equilibrium, proportional torque must cover uncompensated gravity.
        balance = 12 * radians(errors[-1]) - residual_mass * 9.81 * .3 * sin(angle)
        assert abs(balance) < 1e-6, (name, balance)
        rmse = sqrt(sum(e*e for e in errors) / len(errors))
        mae = sum(map(abs, errors[-200:])) / 200
        assert sum(r["saturated"] for r in rows) == (3 if mass == 1 else 4)
        expected = {"A1": (7.012034, 5.767436), "A2": (8.687782, 7.922326),
                    "B1": (4.468781, 0.0), "B2": (5.548796, 3.170993)}
        assert abs(rmse - expected[name][0]) < 1e-6
        assert abs(mae - expected[name][1]) < 1e-6
        print(f"Verified {name}: RMSE {rmse:.6f}, final MAE {mae:.6f} deg")
        traces[name] = rows
    return traces


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        run(folder)
