"""Run python -m dashboard.build from the repository root."""
import json
import csv
from html import escape
from pathlib import Path
from spec2epsilon.__version__ import __version__ as package_version
from spec2epsilon.dispersion import dispersion, cauchy
from spec2epsilon.atlas import benchmark, published, solvent_stats, solvents
from spec2epsilon.advice import recommendations, exclusions
from spec2epsilon.denominator import profile

ROOT = Path(__file__).resolve().parent


def records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=15))


def packed(frame):
    return json.loads(frame.to_json(orient="split", index=False, double_precision=15))


def render(server=False):
    runs = []
    for standard in (True, False):
        f, p = benchmark(standard)
        report = recommendations(p)
        omit = exclusions(report)
        selected_fits, selected_points = benchmark(standard, exclude=omit)
        selected_points = selected_points.loc[selected_points.training, [
            "series", "solvent", "epsilon", "nr", "peak", "unit", "energy", "x",
            "error_meV", "extrapolation"]]
        profiles = []
        protic = set(solvents().query("protic").Solvent)
        for label, drop in [("Recommended calibration", omit), ("All aprotic", protic),
                            ("All eligible peaks", set())]:
            stats, curve, folds = profile(p[~p.solvent.isin(drop)])
            profiles.append(dict(label=label, stats=stats, folds=records(folds),
                                 curve=curve.round(8).values.tolist()))
        runs.append(dict(recommended=dict(f=records(selected_fits), p=packed(selected_points)),
                         f=records(f), p=packed(p), advice=records(report),
                         omit=sorted(omit), profiles=profiles,
                         stats=[records(solvent_stats(a).reset_index()) for a in (p, p[~p.extrapolation])],
                         metrics=[len(f), len(p), round(f.R2.median(), 3),
                                  round(f.Q2.median(), 3), round(f.MAE_meV.median(), 1)]))
    with (ROOT.parent / "spec2epsilon/data/film_permittivity.csv").open(encoding="utf8") as file:
        references = list(csv.DictReader(file))
    for row in references:
        row["epsilon"] = float(row["epsilon"])
        row["reported_uncertainty"] = float(row["reported_uncertainty"] or 0) or None
    with (ROOT.parent / "spec2epsilon/data/film_indices.csv").open(encoding="utf8") as file:
        indices = list(csv.DictReader(file))
    curves = dispersion()
    for row in curves:
        limits = list(map(float, row["wavelengths_um"].split()))
        row["fit_632nm"] = (round(cauchy(row, 0.6328**-2), 5)
                            if row["model"].startswith("Cauchy") and min(limits) <= 0.6328 <= max(limits)
                            else None)
    data = json.dumps([runs, records(solvents()), packed(published()), references, indices, curves], ensure_ascii=False, separators=(",", ":"))
    template = (ROOT / "template.html").read_text(encoding="utf8")
    scripts = "\n".join((ROOT / name).read_text(encoding="utf8") for name in ("films.js", "evidence.js", "comparison.js", "indices.js", "nemo.js"))
    return template.replace("/* FILM_JS */", scripts).replace(
        "PACKAGE_VERSION", escape(package_version)).replace(
        "API_MODE", json.dumps(server)).replace("DATA_JSON", data.replace("<", r"\u003c"))


if __name__ == "__main__":
    path = ROOT.parent / "docs" / "index.html"
    path.parent.mkdir(exist_ok=True)
    path.write_text(render(), encoding="utf8")
