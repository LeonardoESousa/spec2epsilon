"""Protect the new published series, eligibility and original energy units."""
import unittest
from spec2epsilon.atlas import published, benchmark, solvents

class PublishedSeriesTests(unittest.TestCase):
    def test_new_collection(self):
        raw=published()
        new=raw[raw.collection=="takeda_data_monkman_v1"]
        self.assertEqual((len(new),new.series.nunique(),new.source.nunique()),(116,23,8))
        existing=raw[raw.collection!="takeda_data_monkman_v1"]
        self.assertFalse(set(new.source.str.casefold())&set(existing.source.str.casefold()))
        self.assertEqual(new.exclude_reason.ne("").sum(),5)
        self.assertEqual(new.unit.eq("eV").sum(),19)
        self.assertEqual(new.secondary_nm.notna().sum(),22)
        self.assertFalse(new.duplicated(["series","Solvent"]).any())
        fits,points=benchmark(data=new)
        self.assertEqual((len(fits),len(points)),(22,111))
        self.assertFalse(points.probe.str.startswith("PSeZ").any())
        peak=points[(points.probe=="4CzIPN")&(points.Solvent=="Methylcyclohexane")].iloc[0]
        self.assertEqual((peak.unit,peak.peak,peak.energy),("eV",2.58,2.58))
        ether=solvents().set_index("Solvent").loc["2-Methyltetrahydrofuran"]
        self.assertEqual((ether.epsilon,ether.nr,ether.protic),(6.97,1.406,False))

    def test_expanded_atlas_recommendations(self):
        from spec2epsilon.advice import default_selection, recommendations
        fits,points=benchmark()
        self.assertEqual((len(fits),len(points),points.source.nunique()),(99,715,36))
        report=recommendations(points)
        evidence=report.set_index("name")
        self.assertEqual(evidence.loc["1,4-Dioxane","decision"],"Exclude · empirical")
        self.assertEqual(evidence.loc["Methanol","decision"],"Exclude · protic")
        self.assertAlmostEqual(evidence.loc["All protic","gain"],-0.001039,places=5)
        self.assertAlmostEqual(evidence.loc["All protic","with_all_gain"],0.005506,places=5)
        self.assertEqual(default_selection(["Diox","IPA","Tol","MeOH","EtOH","H2O","Custom"],report),["Tol","Custom"])
