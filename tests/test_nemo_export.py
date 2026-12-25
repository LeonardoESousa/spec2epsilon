import io
import json
import shutil
import subprocess
import unittest
from pathlib import Path

import numpy as np

from spec2epsilon.atlas import benchmark
from spec2epsilon.visualization import characterize


class NemoExportTests(unittest.TestCase):
    def test_errors_use_only_calibration_points(self):
        fits, points = benchmark(exclude=["1,4-Dioxane"])
        series = "D03 · 1-Mes"
        g = points[(points.series == series) & points.training]
        f = fits[fits.series == series].iloc[0]
        _, cov = np.polyfit(-g.x, g.energy, 1, cov=True)
        np.testing.assert_allclose([f.chi_err, f.E_vac_err], np.sqrt(np.diag(cov)))

    @unittest.skipUnless(shutil.which("node"), "Browser export requires Node.js")
    def test_browser_fit_roundtrip(self):
        folder = Path(__file__).resolve().parents[1] / "dashboard"
        js = "\n".join((folder / name).read_text(encoding="utf-8")
                       for name in ("films.js", "nemo.js"))
        eps = np.array([2.0, 2.4, 6.0, 8.93, 35.7])
        nr = np.array([1.426, 1.497, 1.372, 1.424, 1.344])
        st, opt = (eps - 1)/(eps + 1), (nr**2 - 1)/(nr**2 + 1)
        energies = 1240 / np.array([440, 463, 539, 555, 617])
        params, cov = characterize((st, opt), energies)
        name = 'Dye "π" β'
        points = [dict(x=x, energy=y) for x, y in zip(2*st-opt, energies)]
        script = js + """
const sum = (p, fn) => p.reduce((a, r) => a + fn(r), 0)
const [points,name,chi,E_vac] = JSON.parse(require('fs').readFileSync(0,'utf8'))
const f={chi,E_vac},stats=fitStats(points,f)
if(!canExport(f,stats)) throw Error('valid fit rejected')
const exact=points.map(r=>({...r,energy:E_vac-chi*r.x}))
if(canExport(f,fitStats(exact,f))) throw Error('singular fit accepted')
nemoFile(name,f,stats.cov).arrayBuffer().then(a=>process.stdout.write(Buffer.from(a)))
"""
        data = subprocess.check_output(["node", "-e", script],
                                       input=json.dumps([points, name, *params]).encode())
        fit = np.load(io.BytesIO(data), allow_pickle=True).item()
        self.assertEqual(fit["schema_version"], 1)
        self.assertEqual(fit["molecule"], name)
        np.testing.assert_allclose([fit["chi"], fit["E_vac"]], params)
        np.testing.assert_allclose(fit["covariance_matrix"], cov, rtol=2e-6)
        np.linalg.cholesky(fit["covariance_matrix"])
