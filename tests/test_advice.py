import unittest
from spec2epsilon.atlas import benchmark
from spec2epsilon.advice import compare, recommendations


class AdviceTests(unittest.TestCase):
    def setUp(self):
        self.points = benchmark()[1]
        self.points = self.points[self.points.collection.isin(["dtu_v1", "samsonova_v1"])]

    def test_paired(self):
        d = compare(self.points, ["1,4-Dioxane"])
        self.assertEqual((len(d), int((d.gain_meV > 0).sum())), (12, 2))
        p = compare(self.points, ["Ethanol", "Water"])
        self.assertEqual(len(p), 1)
        self.assertAlmostEqual(p.before.iloc[0], 0.101828, places=5)
        self.assertAlmostEqual(p.after.iloc[0], 0.135077, places=5)

    def test_group_votes(self):
        a = recommendations(self.points).set_index("name")
        self.assertEqual(a.loc["All protic", "decision"], "Exclude · protic")
        self.assertEqual(a.loc["1,4-Dioxane", "sources"], 5)
        self.assertEqual(a.loc["1,4-Dioxane", "wins"], 5)

    def test_expanded(self):
        from spec2epsilon.advice import default_selection
        f, p = benchmark()
        new = p[p.collection == "literature_v1"]
        self.assertEqual((len(new), new.source.nunique(), new.series.nunique()), (84, 4, 7))
        added = p[p.collection == "solvatochromism_v1"]
        self.assertEqual((len(added), added.source.nunique(), added.series.nunique()), (221, 9, 22))
        # Keep the original snapshot regression tied to its source collections.
        # New datasets can legitimately change aggregate recommendation evidence.
        previous = p[p.collection.isin([
            "dtu_v1", "samsonova_v1", "literature_v1", "recovered_v1",
            "recent_projects_v1", "solvatochromism_v1",
        ])]
        report = recommendations(previous)
        d = report.set_index("name").loc["1,4-Dioxane"]
        self.assertGreaterEqual(d.wins, 7)
        protic = report[report.decision == "Exclude · protic"].set_index("name")
        self.assertEqual(protic.loc["All protic", "omitted_aprotics"], "1,4-Dioxane")
        self.assertEqual(protic.loc["Ethanol", "evidence"], "Retain")
        self.assertEqual(protic.loc["Water", "evidence"], "Retain")
        self.assertEqual(protic.loc["1-Butanol", "evidence"], "Limited data")
        self.assertAlmostEqual(protic.loc["All protic", "gain"], -0.001089, places=5)
        self.assertAlmostEqual(protic.loc["All protic", "with_all_gain"], 0.001586, places=5)
        self.assertEqual(default_selection(["Diox", "IPA", "Tol", "MeOH", "EtOH", "H2O", "Custom"],
                                           report), ["Tol", "Custom"])

    def test_profile(self):
        import numpy as np
        from spec2epsilon.denominator import losses, profile
        from spec2epsilon.advice import exclusions
        points = self.points.copy()
        p = points[~points.solvent.isin(exclusions(recommendations(points)))]
        g = p[p.series == "D03 · 1-Mes"]
        for bad in (-0.01, 1.01, np.nan, np.inf):
            with self.assertRaises(ValueError):
                losses(g, [bad, 1.])
        inv = []
        for i, t in g.iterrows():
            train = g.drop(i)
            chi, intercept = np.polyfit(-train.x, train.energy, 1)
            inv.append(abs((intercept-t.energy)/chi-t.x)/2)
        self.assertAlmostEqual(losses(g, np.array([1.]))[0,0], np.mean(inv))
        e, opt = p.epsilon, p.nr**2
        synthetic = p.assign(energy=3-.5*(2*(e-1)/(e+0.5)-(opt-1)/(opt+0.5)))
        result, _, folds = profile(synthetic, [0., 0.5, 1.])
        for key in ["alpha", "emission"]:
            self.assertEqual(result[key]["n"], 0.5)
            self.assertAlmostEqual(result[key]["nested"], 0., places=7)
