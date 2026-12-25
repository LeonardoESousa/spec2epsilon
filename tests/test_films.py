import shutil
import subprocess
import unittest
from pathlib import Path


@unittest.skipUnless(shutil.which("node"), "Browser math tests require Node.js")
class FilmTests(unittest.TestCase):
    def test_inverse_and_csv(self):
        src = Path(__file__).resolve().parents[1] / "dashboard" / "films.js"
        test = r"""
const assert = require('node:assert/strict')
const sum = (p, fn) => p.reduce((a, r) => a + fn(r), 0)
const refs = [{Solvent:'1,4-Dioxane', aliases:'Diox', epsilon:2.2, nr:1.42}]
assert.equal(calibration('Solvent,Probe\n1,4-Dioxane,500')[0].energy, 2.48)
assert.equal(calibration('Solvent,epsilon,nr,Probe\nDiox,2.1,1.4,500\nHost,,1.5,600')[0].epsilon,2.1)
assert.equal(films[0].peak,'600')
const groups = readComparison('Solvent,epsilon,nr,A,B\nDiox,2.1,1.4,500,\nPS,,1.5,600,2.0')
assert.deepEqual(groups.map(t=>t.unit),['nm','eV'])
assert.deepEqual(groups.map(t=>t.points.length),[1,0])
assert.equal(films[0].name,'Host')
assert.throws(()=>readComparison('Solvent,epsilon,nr,A,B\nPS,,,600,2.0'))
assert.equal(filmEstimates(groups,[])[0].epsilon,null)
assert.equal(parseFilms('Film,eV,nr\n"Host, A",2.0,1.4')[0].unit,'eV')
const fit = {chi:0.25, E_vac:3}
const p = [0.25,0.5,1,1.25].map(x => ({x,energy:3-0.25*x}))
const {pairs} = fitDraws(p,fit)
assert.equal(pairs.length,10000)
const energy = 3-0.25*(2*0.6-(2.25-1)/(2.25+1))
const r = predictFilm(pairs,energy,1.5)
assert.ok(Math.abs(r.epsilon-4)<1e-12)
assert.equal(r.p16,r.p84)
assert.equal(predictFilm(pairs,3,1.5).accepted,0)
assert.equal(predictFilm(pairs,1,1.5).epsilon,null)
"""
        subprocess.run(["node", "-e", src.read_text(encoding="utf8") + test], check=True)
