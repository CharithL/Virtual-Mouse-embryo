"""Software checks on toy inputs. They never simulate a mouse condition or open altered.json."""
import unittest
from pathlib import Path
import numpy as np
import model as m
from score import DAYS, score


def toy(lock, handicap=0., overlap=True):
    p = m.Params(sprout=0., alpha=0., gamma=0.)
    shape = (10, 2)
    x = m.sites(shape)[:, 0]
    w = np.stack([(x < (1.1 if overlap else .5)) * 1., (x > (-.1 if overlap else .5)) * 1.])
    w /= w.sum(0)
    chemo = np.zeros_like(w)
    return m.compete(w, chemo, np.eye(2), lambda t: np.array([handicap, 0.]), shape, p, 0, 5, False, lock)[0]


class Checks(unittest.TestCase):
    def test_overlapping_loser_gives_way(self):
        self.assertGreater(toy("overlap", 2.)[1].mean(), .95)

    def test_separated_loser_keeps_its_space(self):
        np.testing.assert_allclose(toy("overlap", 2., overlap=False)[0].mean(), .5, atol=.01)

    def test_calendar_lock_freezes(self):
        np.testing.assert_allclose(toy(0., 2.)[0], .5)

    def test_density_bounded(self):
        w = toy("overlap", 1.)
        self.assertTrue((w >= 0).all() and (w.sum(0) <= 1 + 1e-9).all())

    def test_warp_hits_border_and_ends(self):
        p = m.Params()
        np.testing.assert_allclose(m.warp(np.array([0, p.f_thal, 1.]), p), [0, p.f_ctx, 1])

    def test_laplacian_conserves(self):
        w = np.random.default_rng(0).random((3, 200))
        np.testing.assert_allclose(m.laplacian(w, (10, 20)).sum(1), 0, atol=1e-8)

    def test_removal_labels(self):
        _, pad, row = m.sources(m.Params())
        self.assertEqual(m.lost_inputs(m.Condition(remove="rowC"), pad, row).sum(), m.PAD_ARCS)
        self.assertEqual(m.lost_inputs(m.Condition(remove="pad"), pad, row).sum(), pad.sum())

    def test_scorer_on_invented_numbers(self):
        obs = {"anibal_martinez_2025": {"E14": {"ctx_lip": 2.}},
               "woolsey_wann_1976": {"rowC_percent": {d: 50 for d in DAYS}}}
        ks = ("ctx_pad", "ctx_lip", "thal_pad", "thal_lip", "cluster", "rowC")
        cs = ["normal", "E14", "E14_nowaves", "pad_P0", "nowaves"] + ["rowC_" + d for d in DAYS]
        t = {(c, k): 1. for c in cs for k in ks}
        r = score(t, obs)
        self.assertFalse(r["T1_E14_lip_grows"][0]); self.assertTrue(r["T2_P0_border_holds"][0])
        self.assertFalse(r["T5_rowC_curve"][0])
        t["E14", "ctx_lip"] = 2.
        self.assertTrue(score(t, obs)["T1_E14_lip_grows"][0])

    def test_only_scorer_opens_altered_data(self):
        here = Path(__file__).parent
        self.assertNotIn("altered.json\")", (here / "run.py").read_text())
        self.assertNotIn("json", (here / "model.py").read_text())


if __name__ == "__main__":
    unittest.main()
