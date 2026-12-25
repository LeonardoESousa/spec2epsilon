import unittest

import numpy as np
import pandas as pd

from spec2epsilon.atlas import benchmark, published, solvent_stats, standardize
from spec2epsilon.visualization import characterize


class AtlasTests(unittest.TestCase):
    def test_films_and_projects(self):
        raw = published()
        films = raw[raw.host.notna()]
        self.assertEqual(len(films), 36)
        self.assertTrue(films.epsilon.isna().all())
        self.assertEqual(set(films[films.host == "PS"].probe), {"1-Mes", "DCM2"})
        projects = raw[raw.collection == "recent_projects_v1"]
        self.assertEqual((len(projects), projects.exclude_reason.ne("").sum()), (48, 13))
        fits, points = benchmark(data=projects)
        self.assertEqual((len(fits), len(points), fits.Q2.notna().sum()), (9, 33, 4))

    def test_collection(self):
        raw = published()
        raw = raw[raw.collection == "dtu_v1"]
        fits, points = benchmark(data=raw)
        self.assertEqual((len(raw), len(fits), len(points), points.solvent.nunique()), (269, 38, 249, 19))
        self.assertEqual(solvent_stats(points).series.sum(), 249)
        self.assertTrue(points.loc[points.solvent == "n-Hexane", "extrapolation"].all())

    def test_original_model_and_holdout(self):
        _, points = benchmark()
        group = points[points.series == "D03 · 1-Mes"]
        test = group[group.Solvent == "Dioxane"].iloc[0]
        train = group[group.Solvent != "Dioxane"]
        params, _ = characterize(((train.epsilon-1)/(train.epsilon+1),
                                  (train.nr**2-1)/(train.nr**2+1)), train.energy)
        self.assertAlmostEqual(test.error_meV, 1000*(test.energy-params[1]+params[0]*test.x), places=3)
        fits, _ = benchmark(exclude=["1,4-Dioxane"])
        result = fits[fits.series == test.series].iloc[0]
        np.testing.assert_allclose([result.chi, result.E_vac], params, atol=1e-6)

    def test_targets_and_aliases(self):
        df = pd.DataFrame(dict(Solvent=[" Tol ", "THF", "Film"], epsilon=[2.5, np.nan, 3.2], nr=[1.5]*3))
        new = standardize(df)
        self.assertEqual(df.epsilon.iloc[0], 2.5)
        self.assertEqual(new.epsilon.iloc[0], 2.3741)
        pd.testing.assert_frame_equal(df.iloc[1:], new.iloc[1:])

    def test_duplicate(self):
        raw = published()
        with self.assertRaises(ValueError):
            benchmark(data=pd.concat([raw, raw.iloc[:1]]))

    def test_short_upload_and_api(self):
        from io import StringIO
        from spec2epsilon import analysis
        from spec2epsilon.visualization import load_data
        csv = "solvent,Dye\n tol ,480\nACN,552\nTHF,506\nCyH,470\n"
        data = load_data(StringIO(csv))
        self.assertAlmostEqual(data.epsilon.iloc[0], 2.3741)
        self.assertAlmostEqual(data.nr.iloc[1], 1.3442)
        _, fits, _ = analysis(StringIO(csv))
        self.assertTrue(np.isfinite(fits.Q2.iloc[0]))
        with self.assertRaisesRegex(ValueError, "Typo"):
            load_data(StringIO(csv + "Typo,450\n"))
        old = load_data(StringIO("Solvent,epsilon,nr,Dye\nTol,,1.51,450\nTHF,7.6,,500\n"))
        self.assertTrue(pd.isna(old.epsilon.iloc[0]))
        self.assertEqual(old.nr.iloc[0], 1.51)
        self.assertEqual(old.epsilon.iloc[1], 7.6)
        self.assertEqual(old.nr.iloc[1], 1.405)

    def test_grouped_cv(self):
        from spec2epsilon.atlas import reliability
        x = np.arange(4)
        self.assertEqual(reliability(x, 5-x, list("ABCD"))["Q2"], 1.)
        for labels, y in [(["Tol","Toluene","THF","ACN"],5-x), (list("ABCD"),np.ones(4))]:
            self.assertTrue(np.isnan(reliability(x, y, labels)["Q2"]))

    def test_atlas_provenance(self):
        from spec2epsilon.atlas import solvents
        self.assertTrue(solvents().reference.str.len().gt(0).all())
        self.assertTrue(published().source.str.startswith("10.").all())
        fits, points = benchmark()
        self.assertNotIn("DMPA", set(points.Solvent))
        self.assertIn("N01 · Nile Red", set(fits.series))
        stats = solvent_stats(points)
        self.assertTrue(stats.loc[stats.sources < 3, "S_meV"].isna().all())
