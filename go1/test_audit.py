import json
import unittest

from audit import (
    HERE,
    KEYS,
    LIBRARY,
    METHODS,
    ONLINE,
    read,
    success,
    summarize,
    verify_online,
)


class Audit(unittest.TestCase):
    def test_boundaries(self):
        row = {"min_z": 0.2, "min_up_z": 0.9, "dx": 0.30}
        self.assertEqual(success(row), 1)
        for field, value in [("min_z", 0.14), ("min_up_z", 0.5), ("dx", 0.299999)]:
            self.assertEqual(success({**row, field: value}), 0)
        with self.assertRaises(ValueError):
            success({**row, "min_z": float("nan")})

    def test_paired_cases(self):
        rows = read(HERE / "heldout.csv")
        verify_online(rows, read(HERE / "paired.csv"))

        def passing(method):
            return {
                int(r["cycle"])
                for r in rows
                if r["force"] == "-150" and r["method"] == method and success(r)
            }

        nominal, slow = passing("nominal"), passing("slow")
        self.assertEqual(slow - nominal, {102})
        self.assertEqual(nominal - slow, {122})
        with self.assertRaises(ValueError):
            verify_online(rows[:-1], read(HERE / "paired.csv"))

    def test_viewer_data(self):
        page = (HERE / "viewer.html").read_text(encoding="utf8")
        data = json.loads(page.split('id="records">', 1)[1].split("</script>", 1)[0])
        rows = read(HERE / "heldout.csv")
        self.assertEqual(
            data,
            [
                [
                    int(r["force"]),
                    METHODS.index(r["method"]),
                    int(r["cycle"]),
                    *[float(r[k]) for k in ("min_z", "min_up_z", "dx", "dy")],
                ]
                for r in rows
            ],
        )

    def test_hindsight(self):
        rows = read(HERE / "paired.csv")
        extra = {
            (int(r["cycle"]), int(r["force"]))
            for r in rows
            if r["split"] == "heldout"
            and int(r["force"]) != 0
            and int(r["library_count"])
            and not any(int(r[m]) for m in METHODS)
        }
        self.assertEqual(extra, {(97, -150), (102, 150)})

    def test_grid_validation(self):
        commands = list(ONLINE.items()) + [("library", config) for config in LIBRARY]
        rows = [
            {
                "split": split,
                "cycle": cycle,
                "force": force,
                "method": m,
                "vx_set": vx,
                "vy_set": vy,
                "hold_ticks": h,
                "min_z": 0.3,
                "min_up_z": 1.0,
                "dx": 0.35,
                "success": 1,
            }
            for split, cycle, force in KEYS
            for m, (vx, vy, h) in commands
        ]
        self.assertEqual(len(rows), 1632)
        self.assertEqual(len(summarize(rows)), 48)
        for broken in (
            rows[:-1],
            rows + [rows[0]],
            rows[:-1] + [{**rows[-1], "success": 0}],
        ):
            with self.assertRaises(ValueError):
                summarize(broken)


if __name__ == "__main__":
    unittest.main()
