"""Checks on every adapter function that needs no GPU and no model."""
import unittest
import numpy as np
import adapter


class TestAdapter(unittest.TestCase):
    def setUp(self):
        self.genes = ["AAA", "BBB", "CCC", "DDD", "EEE"]
        self.ctrl = np.array([5.0, 3.0, 0.0, 9.0, 1.0], dtype=np.float32)
        self.idx = {g: i for i, g in enumerate(self.genes)}

    def test_top_genes_ranks_high_to_low_and_drops_zeros(self):
        self.assertEqual(adapter._top_genes(self.ctrl, self.genes, k=5),
                         "DDD AAA BBB EEE")   # CCC is zero, excluded

    def test_parse_drops_genes_outside_the_dataset(self):
        up, down = adapter.parse_genes("+DDD +AAA -EEE -ZZZ noise", self.idx)
        self.assertEqual(up, ["DDD", "AAA"])
        self.assertEqual(down, ["EEE"])

    def test_signed_rank_respects_order_and_sign(self):
        v = adapter.signed_rank_vector(["DDD", "AAA"], ["EEE"], self.genes)
        self.assertGreater(v[self.idx["DDD"]], v[self.idx["AAA"]])
        self.assertGreater(v[self.idx["AAA"]], 0)
        self.assertLess(v[self.idx["EEE"]], 0)
        self.assertEqual(v[self.idx["BBB"]], 0)

    def test_prompt_matches_the_card(self):
        p = adapter.build_prompt("Gene knockdown: X.", self.genes, self.ctrl,
                                 np.maximum(0, self.ctrl - 1))
        self.assertTrue(p.startswith(adapter.PREAMBLE))
        self.assertLess(p.index("Source:"), p.index("Mean Global prediction:"))
        self.assertLess(p.index("Mean Global prediction:"), p.index("Target:"))
        self.assertNotIn("<|think|>", p)

    def test_crispr_needs_a_knowledge_graph_sentence(self):
        h = {"kg": {"MAPT": " MAPT encodes tau. "}}
        self.assertEqual(adapter.describe(h, {"kind": "crispr", "target": "mapt"}),
                         "Gene knockdown: MAPT encodes tau.")
        with self.assertRaises(KeyError):
            adapter.describe(h, {"kind": "crispr", "target": "SOX2"})

    def test_compound_fields(self):
        t = adapter.describe({}, {"kind": "compound", "name": "Panobinostat",
                                  "smiles": "CC", "concentration": "0.5 uM"})
        for field in ("Drug name:", "Drug SMILES:", "Concentration:"):
            self.assertIn(field, t)

    def test_sampling_matches_the_card(self):
        self.assertEqual(adapter.TEMPERATURE, 0.7)
        self.assertEqual(adapter.MAX_NEW_TOKENS, 8192)


if __name__ == "__main__":
    unittest.main(verbosity=2)
