"""Run with python -B -m unittest -v test_protocol."""

import csv
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
import reproduce as run
from s1 import data, audit, metrics
from s4 import protocol as q
from s5 import protocol as s5


class Protocol(unittest.TestCase):
    def test_design(self):
        run.plan()
        with (run.ARCHIVE / "02_groups.csv").open() as f:
            self.assertEqual(
                [tuple(list(r.values())[1:]) for r in csv.DictReader(f)],
                list(data.GROUPS),
            )
        self.assertEqual(len([j for j in s5.jobs("formal") if j.method in q.CAL]), 240)

    def test_split(self):
        for i in range(1, 11):
            source, a, b = q.split(i)
            self.assertEqual(sorted(source + a + b), list(range(15)))
            self.assertEqual([k % 3 for k in a + b], [0, 1, 2] * 2)

    def test_copies(self):
        pair = ((1, audit.KA04, 16, 0), (1, audit.KA04, 17, 0))
        self.assertEqual(audit._reason(*pair, True), "verified_test_copy")
        self.assertNotEqual(audit._reason(*pair, False), "verified_test_copy")
        self.assertEqual(
            audit._reason((1, 1, 1, 0), pair[1], True), "development_test_overlap"
        )

    def test_weights_and_ties(self):
        y = np.repeat(np.arange(3), 120)
        p = np.eye(3)[y]
        keep = np.ones(360, bool)
        keep[120:140] = False
        self.assertEqual(
            metrics.measure({}, p, y, data.GROUPS[0], keep)[0]["macro_f1"], 100
        )
        p[:60] = [0.51, 0.49, 0]
        p[60:120] = [0, 1, 0]
        vote = metrics.measure({}, p, y, data.GROUPS[0], keep)[1][0]
        self.assertEqual((vote["vote_tie"], vote["vote"]), (1, 1))

    def test_read_only(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            with self.assertRaises(ValueError):
                run.newdir(SimpleNamespace(out=root / "new", data=root))
            with self.assertRaises(FileExistsError):
                run.newdir(SimpleNamespace(out=root, data=None))

    def test_views(self):
        import torch
        from fig3 import signals

        b = torch.randn(8, 1, 2048)
        views, keep, *_ = signals.draw(b)
        self.assertTrue(keep[:, [0, -1]].all())
        for key, (mask, noise) in signals.CONFIG.items():
            ref = signals._FactorViews(2000, "cpu").view(b, mask=mask, noise=noise)
            self.assertLessEqual(float((ref - views[key]).abs().max()), 1e-6)

    def test_effects(self):
        def rows(path):
            with path.open() as f:
                return list(csv.DictReader(f))

        with tempfile.TemporaryDirectory() as t:
            run.summarize(rows(run.ARCHIVE / "04_panel_scores.csv"), Path(t))
            refs = rows(run.ARCHIVE / "07_effects.csv")
            for r in rows(Path(t) / "effects.csv"):
                if r["metric"].endswith("vote"):
                    continue
                for effect in ["mask", "joint"]:
                    old = next(
                        x
                        for x in refs
                        if x["scope"] == "all"
                        and x["role"] == r["role"]
                        and x["effect"] == effect
                    )
                    self.assertAlmostEqual(
                        float(old[r["metric"] + "_pp"]),
                        float(r[effect + "_pp"]),
                        places=8,
                    )
