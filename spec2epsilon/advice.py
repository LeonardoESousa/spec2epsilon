"""Matched prediction targets for inverse dielectric and emission validation."""
import numpy as np
import pandas as pd
from .atlas import solvents, _lookup


def compare(points, omit):
    """Positive gains mean smaller errors on the same other solvents."""
    rows = []
    for series, g in points.groupby("series"):
        remove = g.solvent.isin(omit).to_numpy()
        if not remove.any() or (~remove).sum() < 4:
            continue
        x, y = g.x.to_numpy(), g.energy.to_numpy()
        design = np.column_stack([np.ones(len(g)), -x])

        def error(mask, i):
            if np.ptp(x[mask]) < 1e-10:
                return np.nan, np.nan
            e, chi = np.linalg.lstsq(design[mask], y[mask], rcond=None)[0]
            residual = abs(y[i] - e + chi*x[i])
            # x = 2 alpha_st - alpha_opt. Compare without clipping.
            return residual/(2*abs(chi)) if abs(chi) > 1e-10 else np.nan, 1000*residual

        pairs = []
        for i in np.flatnonzero(~remove):
            full = np.arange(len(g)) != i
            pairs.append((*error(full, i), *error(full & ~remove, i)))
        if np.isfinite(pairs).all():
            before, em, after, reduced = np.mean(pairs, axis=0)
            rows.append((series, g.source.iloc[0], before, after, before-after, em-reduced))
    return pd.DataFrame(rows, columns=["series", "source", "before", "after", "gain", "gain_meV"])


def recommendations(points):
    refs = solvents()
    if not refs.protic.isin([True, False]).all():
        raise ValueError("Classify each reference solvent as protic or aprotic")
    protic = set(refs.loc[refs.protic, "Solvent"])
    aprotic = points[~points.solvent.isin(protic)]
    rows = []
    # Decide aprotics first, independent of all protic observations.
    names = set(points.solvent.unique())
    drop = set()
    for name in sorted(names - protic) + sorted(names & protic) + ["All protic"]:
        physical = name in protic or name == "All protic"
        if physical:
            data = points if name == "All protic" else points.loc[
                ~points.solvent.isin(protic) | (points.solvent == name)]
        else:
            data = aprotic
        candidate = protic if name == "All protic" else [name]
        baseline = {}
        if physical:
            original = compare(data, candidate).groupby("source").gain.median()
            baseline = dict(with_all_gain=original.median(), with_all_sources=len(original),
                            with_all_wins=int((original > 0).sum()),
                            omitted_aprotics=", ".join(sorted(drop)))
            data = data.loc[~data.solvent.isin(drop)]
        paired = compare(data, candidate)
        grouped = paired.groupby("source")[["gain", "gain_meV"]].median()
        count = len(grouped)
        wins = int((grouped.gain > 0).sum())
        gain = grouped.gain.median()
        if count < 3:
            decision = "Limited data"
        elif wins * 3 >= 2 * count and gain > .005:
            decision = "Exclude · empirical"
        elif gain > 0 or wins * 3 >= 2 * count:
            decision = "Review"
        else:
            decision = "Retain"
        if not physical and decision == "Exclude · empirical":
            drop.add(name)
        rows.append(dict(name=name, series=len(paired), sources=count, wins=wins,
                         gain=gain, gain_meV=grouped.gain_meV.median(),
                         before=paired.before.median(), after=paired.after.median(),
                         evidence=decision.replace(" · empirical", ""), **baseline,
                         decision="Exclude · protic" if physical else decision))
    return pd.DataFrame(rows).sort_values("gain", ascending=False)


def exclusions(report):
    """Include protic reference solvents even without published examples."""
    refs = solvents()
    return set(refs.loc[refs.protic, "Solvent"]) | set(
        report.loc[report.decision == "Exclude · empirical", "name"])


def default_selection(labels, report):
    lookup, omit = _lookup(), exclusions(report)
    return [s for s in labels if lookup.get(str(s).strip().casefold(), (s,))[0] not in omit]


def sensitivity(x, energy, labels, selected):
    """Signed parameter changes when toggling one point in a calibration."""
    x, y, selected = np.asarray(x), np.asarray(energy), np.asarray(selected, dtype=bool)

    def fit(mask):
        if mask.sum() < 3 or np.ptp(x[mask]) < 1e-10:
            return np.full(2, np.nan)
        return np.linalg.lstsq(np.column_stack([np.ones(mask.sum()), -x[mask]]),
                               y[mask], rcond=None)[0]
    base = fit(selected)
    rows = []
    for i, label in enumerate(labels):
        change = selected.copy()
        change[i] = not change[i]
        e, chi = 1000*(fit(change)-base)
        rows.append(dict(solvent=label, action="Remove" if selected[i] else "Add",
                         delta_Evac_meV=e, delta_chi_meV=chi))
    return pd.DataFrame(rows)
