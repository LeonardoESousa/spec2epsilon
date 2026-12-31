import unittest
from spec2epsilon.atlas import benchmark, solvents
from spec2epsilon.dispersion import dispersion, cauchy


class DispersionTests(unittest.TestCase):
    def test_curves(self):
        rows = dispersion()
        by_name = {r['name']: r for r in rows}
        self.assertEqual(len(rows), len(by_name))
        self.assertEqual(set(by_name) - set(solvents().Solvent),
                         {'PS', 'PMMA', 'Zeonex', 'CBP', 'TCTA', 'DPEPO'})
        for row in rows:
            self.assertTrue(row['doi'].startswith('10.'))
            self.assertTrue(1 < row['n_inf'] < 2)
        # Exclude the 12.9 micron pole in carbon tetrachloride.
        self.assertAlmostEqual(by_name['Carbon tetrachloride']['n_inf'], 2.094**0.5, places=5)
        self.assertAlmostEqual(cauchy(by_name['PS'], .6328**-2), 1.587, delta=.001)
        self.assertAlmostEqual(by_name['CBP']['n_inf'], 1.66, places=2)

    def test_paired(self):
        _, old = benchmark()
        _, new = benchmark(electronic=True)
        self.assertTrue(new[['energy','epsilon','series']].equals(old[['energy','epsilon','series']]))
        self.assertTrue((new.nr <= old.nr).all())
        self.assertTrue((new.nr < old.nr).any())
        self.assertTrue((new.nr == old.nr).any())
