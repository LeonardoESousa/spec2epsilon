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

    def test_optical_indices(self):
        path = Path(__file__).resolve().parents[1] / 'spec2epsilon/data/film_indices.csv'
        with path.open(encoding='utf8') as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 6)
        self.assertEqual({row['host']:float(row['nr']) for row in rows},
                         dict(PS=1.587, PMMA=1.489, Zeonex=1.528, CBP=1.80, DPEPO=1.65, TCTA=1.83))
        for row in rows:
            self.assertRegex(row['doi'], r'^10\.\d{4,9}/\S+$')
            self.assertEqual(float(row['wavelength_nm']),632.8)
            self.assertGreater(float(row['reported_precision']),0)

    def test_indices_do_not_override_controls_or_user_values(self):
        import shutil
        import subprocess
        if not shutil.which('node'):
            self.skipTest('Node.js required')
        src = Path(__file__).resolve().parents[1] / 'dashboard/indices.js'
        script = """
const assert = require('node:assert/strict')
const filmIndices = [{host:'PS',nr:'1.587',doi:'ref',wavelength_nm:'632.8'}]
const sample = {host:'PS',nr:1.55}
assert.equal(withIndex(sample,true,null).nr,1.587)
assert.equal(withIndex(sample,false,null).nr,1.55)
assert.equal(withIndex(sample,true,1.6).nr,1.6)
assert.equal(withIndex(sample,true,1.6).nr_doi,undefined)
assert.equal(withIndex({...sample,exclude_reason:'control',nr:null},true,1.6).nr,null)
assert.equal(withIndex({...sample,host:'PS + 7% CA'},true,null).nr,1.587)
assert.equal(hostIndex('Neat 4CzIPN'),undefined)
assert.equal(sample.nr,1.55)
"""
        subprocess.run(['node','-e',src.read_text()+script],check=True)
