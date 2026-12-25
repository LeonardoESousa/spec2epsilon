"""Run python -m dashboard.build from the repository root."""
import json
from pathlib import Path
from spec2epsilon.atlas import benchmark, published, solvent_stats, solvents
from spec2epsilon.advice import recommendations

ROOT = Path(__file__).resolve().parent


def records(frame):
    return json.loads(frame.to_json(orient="records"))


def render(server=False):
    runs = []
    for standard in (True, False):
        f, p = benchmark(standard)
        runs.append(dict(f=records(f), p=records(p), advice=records(recommendations(p)),
                         stats=[records(solvent_stats(a).reset_index()) for a in (p, p[~p.extrapolation])],
                         metrics=[len(f), len(p), round(f.R2.median(), 3),
                                  round(f.Q2.median(), 3), round(f.MAE_meV.median(), 1)]))
    data = json.dumps([runs, records(solvents()), records(published())], ensure_ascii=False)
    return (ROOT / "template.html").read_text(encoding="utf8").replace(
        "API_MODE", json.dumps(server)).replace("DATA_JSON", data.replace("<", r"\u003c"))


if __name__ == "__main__":
    path = ROOT.parent / "docs" / "index.html"
    path.parent.mkdir(exist_ok=True)
    path.write_text(render(), encoding="utf8")
