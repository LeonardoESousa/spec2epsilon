import shutil
import subprocess
import unittest
from pathlib import Path


@unittest.skipUnless(shutil.which("node"), "Browser math tests require Node.js")
class FilmTests(unittest.TestCase):
    def test_inverse_and_csv(self):
        src = Path(__file__).resolve().parents[1] / "dashboard" / "films.js"
        evidence = src.with_name("evidence.js")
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
const diagnostic=filmEstimates([{...groups[0],nr:1.55,exclude_reason:'Ambiguous PL/EL peak'}],[])[0]
assert.equal(diagnostic.epsilon,null)
assert.equal(diagnostic.warning,'Diagnostic only')
assert.equal(diagnostic.accepted,0)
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
const record=(probe,alpha,alpha_error)=>({probe,alpha,alpha_error,nr:1.4,accepted:9900})
const a=record("A",.5,.04), b=record("B",.55,.08)
const pooled=consensus([a,b])
assert.ok(Math.abs(pooled.value-(1.51/.49))<1e-10)
assert.ok(Math.abs(a.weight_pct-80)<1e-8)
assert.equal(consensus([a,{...a},b]).value,pooled.value)
assert.equal(consensus([a,{...b,weak:true}]).probes.length,1)
assert.ok(consensus([a,record("C",.85,.02)]).conflict)
assert.equal(consensus([record("A",.1,.03),record("B",.2,.03)]).value,null)
"""
        subprocess.run(["node", "-e", src.read_text(encoding="utf8") + "\n" + evidence.read_text(encoding="utf8") + test], check=True)
