"""Protect the new published series, eligibility and original energy units."""
import unittest
from spec2epsilon.atlas import published, benchmark, solvents

class PublishedSeriesTests(unittest.TestCase):
    def test_new_collection(self):
        raw=published()
        new=raw[raw.collection=="takeda_data_monkman_v1"]
        self.assertEqual((len(new),new.series.nunique(),new.source.nunique()),(116,23,8))
        existing=raw[(raw.collection!="takeda_data_monkman_v1") & raw.epsilon.notna()]
        self.assertFalse(set(new.source.str.casefold())&set(existing.source.str.casefold()))
        self.assertEqual(new.exclude_reason.ne("").sum(),5)
        self.assertEqual(new.unit.eq("eV").sum(),19)
        self.assertEqual(new.secondary_nm.notna().sum(),22)
        self.assertFalse(new.duplicated(["series","Solvent"]).any())
        dmf=new[new.series.str.startswith("TDM07") & new.Solvent.eq("Dimethylformamide")].iloc[0]
        self.assertEqual(dmf.peak,601)
        self.assertIn("615 nm",dmf.review_flag)
        fits,points=benchmark(data=new)
        self.assertEqual((len(fits),len(points)),(22,111))
        self.assertFalse(points.probe.str.startswith("PSeZ").any())
        peak=points[(points.probe=="4CzIPN")&(points.Solvent=="Methylcyclohexane")].iloc[0]
        self.assertEqual((peak.unit,peak.peak,peak.energy),("eV",2.58,2.58))
        ether=solvents().set_index("Solvent").loc["2-Methyltetrahydrofuran"]
        self.assertEqual((ether.epsilon,ether.nr,ether.protic),(6.97,1.406,False))

    def test_film_collection(self):
        raw=published()
        films=raw[raw.collection=="takeda_data_monkman_films_v1"]
        self.assertEqual((len(films), films.series.nunique(), films.film_doi.nunique()), (43,17,7))
        self.assertTrue(films.epsilon.isna().all())
        self.assertTrue(films.host.notna().all())
        self.assertFalse(films.duplicated(["series","Solvent"]).any())
        self.assertEqual(films.exclude_reason.ne("").sum(),28)
        controls=films.series.str[:5].isin(["TDM04","TDM05","TDM08","TDM14","TDM15","TDM16","TDM17","TDM19","TDM21"])
        mixed=films.series.str.startswith("TDM07") & films.host.eq("TCTA")
        self.assertEqual((controls.sum(),mixed.sum()),(18,1))
        self.assertTrue(films.loc[controls|mixed,"exclude_reason"].ne("").all())
        self.assertTrue(films.loc[films.series.str.startswith("TDM09") & films.host.eq("Zeonex"),"exclude_reason"].eq("").all())
        self.assertTrue(films.loc[films.exclude_reason.ne(""),"nr"].isna().all())
        cbp=films[films.Solvent.str.contains("PL/EL correspondence",regex=False)]
        self.assertEqual(len(cbp),10)
        self.assertTrue(cbp.exclude_reason.ne("").all())
        self.assertTrue(cbp.nr.isna().all())
        peak=films[(films.probe=="4CzIPN")&(films.probe_wt_pct==1)].iloc[0]
        self.assertEqual((peak.unit,peak.peak),("eV",2.48))
        sia=films[(films.probe.str.startswith("SiAz"))&(films.host=="Zeonex")].iloc[0]
        self.assertEqual((sia.peak,sia.film_doi),(481, "10.1021/acsami.0c17295"))
        self.assertTrue(sia.band.startswith("prompt"))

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
