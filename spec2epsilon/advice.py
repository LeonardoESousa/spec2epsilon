"""Paired leave-one-solvent-out comparison on unchanged prediction targets."""
import numpy as np
import pandas as pd


def compare(points, omit):
    rows = []
    for series, g in points.groupby("series"):
        remove = g.solvent.isin(omit).to_numpy()
        if not remove.any() or (~remove).sum() < 4:
            continue
        x, y = g.x.to_numpy(), g.energy.to_numpy()
        design = np.column_stack([np.ones(len(g)), x])
        pairs = []
        for i in np.flatnonzero(~remove):
            full = np.arange(len(g)) != i
            reduced = full & ~remove
            if np.ptp(x[reduced]) < 1e-10:
                continue
            def error(mask):
                beta = np.linalg.lstsq(design[mask], y[mask], rcond=None)[0]
                return abs(y[i] - design[i] @ beta)*1000
            pairs.append((error(full), error(reduced)))
        if len(pairs) == (~remove).sum():
            before, after = np.mean(pairs, axis=0)
            rows.append((series, g.source.iloc[0], before, after, before-after))
    return pd.DataFrame(rows, columns=["series","source","before","after","gain"])


def advice(points, protic):
    rows = []
    for name in sorted(points.solvent.unique()) + ["All protic"]:
        omit = protic if name == "All protic" else [name]
        paired = compare(points, omit)
        groups = paired.groupby("source").gain.median()
        rows.append(dict(name=name, series=len(paired), sources=len(groups),
                         wins=int((groups>0).sum()), gain=groups.median(),
                         before=paired.before.median(), after=paired.after.median()))
    return pd.DataFrame(rows).sort_values("gain", ascending=False)


def recommendations(points):
    from .atlas import solvents
    refs = solvents()
    if not refs.protic.isin([True, False]).all():
        raise ValueError("Classify each reference solvent as protic or aprotic")
    result = advice(points, refs.loc[refs.protic, "Solvent"].tolist())
    result["decision"] = np.select(
        [result.sources < 5, (result.gain >= 5) & (result.wins >= .8 * result.sources)],
        ["Limited data", "Test omission"], default="Retain")
    return result
