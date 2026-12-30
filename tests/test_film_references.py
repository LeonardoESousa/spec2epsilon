import csv
from pathlib import Path
import unittest

from spec2epsilon.atlas import published


class FilmReferences(unittest.TestCase):
    def test_independent_comparators(self):
        path = Path(__file__).resolve().parents[1] / 'spec2epsilon/data/film_permittivity.csv'
        with path.open(encoding='utf8') as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), len({(r['host'],r['doi']) for r in rows}))
        films = published()
        for row in rows:
            self.assertRegex(row['doi'], r'^10\.\d{4,9}/\S+$')
            self.assertTrue(row['conditions'] and row['citation'])
            self.assertGreater(float(row['epsilon']), 1)
            self.assertIn(row['host'], set(films.host.dropna()))
            self.assertNotIn(row['doi'], set(films.source))
        self.assertEqual(sorted(float(r['epsilon']) for r in rows if r['host']=='CBP'), [2.62,2.72])
