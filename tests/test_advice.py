import unittest
from spec2epsilon.atlas import benchmark
from spec2epsilon.advice import compare, recommendations


class AdviceTests(unittest.TestCase):
    def setUp(self):
        self.points = benchmark()[1]
        self.points = self.points[self.points.collection.isin(["dtu_v1", "samsonova_v1"])]

    def test_paired(self):
        d = compare(self.points, ["1,4-Dioxane"])
        self.assertEqual((len(d), int((d.gain > 0).sum())), (12, 2))
        p = compare(self.points, ["Ethanol", "Water"])
        self.assertEqual(len(p), 1)
        self.assertAlmostEqual(p.before.iloc[0], 43.76, places=2)
        self.assertAlmostEqual(p.after.iloc[0], 44.66, places=2)

    def test_group_votes(self):
        a = recommendations(self.points).set_index("name")
        self.assertEqual(a.loc["All protic", "decision"], "Limited data")
        self.assertEqual(a.loc["1,4-Dioxane", "sources"], 5)
        self.assertEqual(a.loc["1,4-Dioxane", "wins"], 2)
