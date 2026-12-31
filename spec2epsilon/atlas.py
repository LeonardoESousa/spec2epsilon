"""Published peak series and leave-one-solvent-out validation."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).with_name("data")


def solvents():
    """Literature defaults with nominal temperatures and sources."""
    return pd.read_csv(DATA / "solvents.csv", keep_default_na=False)


def _lookup():
    result = {}
    for name, eps, nr, aliases in solvents()[["Solvent", "epsilon", "nr", "aliases"]].itertuples(index=False, name=None):
        for alias in [name, *aliases.split("|")]:
            key = alias.strip().casefold()
            if key and key in result:
                raise ValueError(f"Ambiguous solvent alias {alias}")
            if key:
                result[key] = (name, eps, nr)
    return result


def complete_constants(frame):
    """Omitted epsilon column requests lookup. An explicit blank epsilon is a target."""
    if "Solvent" not in frame or not set(frame) - {"Solvent", "epsilon", "nr"}:
        raise ValueError("Provide Solvent and at least one emission column.")
    result = frame.copy()
    lookup = _lookup()
    pairs = result.Solvent.astype(str).str.strip().str.casefold().map(lookup)
    for pos, col in enumerate(("epsilon", "nr"), 1):
        defaults = pairs.map(lambda p: p[pos] if isinstance(p, tuple) else np.nan)
        if col not in result:
            result.insert(pos, col, defaults)
        else:
            values = pd.to_numeric(result[col].replace(r"^\s*$", np.nan, regex=True), errors="raise")
            result[col] = values.fillna(defaults) if col == "nr" else values
        missing = result[col].isna() if col == "nr" or col not in frame else False
        bad = result[col].notna() & (~np.isfinite(result[col]) | (result[col] < 1))
        labels = result.loc[bad | missing, "Solvent"].astype(str).unique()
        if len(labels):
            raise ValueError(f"Supply {col} for {', '.join(labels)}. For a target include an epsilon column and leave its cell blank.")
    return result


def reliability(x, energy, labels):
    """Leave every occurrence of the same solvent out together."""
    x, y = np.asarray(x), np.asarray(energy)
    lookup = _lookup()
    keys = [str(label).strip().casefold() for label in labels]
    groups = np.array([lookup.get(key, (key,))[0] for key in keys])
    errors = np.full(len(y), np.nan)
    for group in np.unique(groups):
        train = groups != group
        if len(set(groups[train])) < 3 or np.ptp(x[train]) < 1e-10:
            continue
        design = np.column_stack([np.ones(len(x)), -x])
        params = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
        errors[~train] = y[~train] - design[~train] @ params
    return _scores(y, errors)


def _scores(y, errors):
    total = np.sum((y - y.mean())**2)
    complete = np.isfinite(errors).all()
    q2 = 1 - errors @ errors / total if complete and total > 1e-20 else np.nan
    rating = ("Insufficient data" if not np.isfinite(q2) else
              "Strong" if q2 >= .8 else "Moderate" if q2 >= .5 else "Weak")
    return dict(Q2=q2, reliability=rating,
                CV_MAE_meV=1000*np.abs(errors).mean() if complete else np.nan)


def standardize(frame):
    """Copy known calibration rows to working constants, preserving targets and labels."""
    result = frame.copy()
    lookup = _lookup()
    for i, label in frame.loc[frame.epsilon.notna(), "Solvent"].items():
        pair = lookup.get(str(label).strip().casefold())
        if pair:
            result.loc[i, ["epsilon", "nr"]] = pair[1:]
    return result


def published():
    """Return all peaks, including uncalibrated media with blank epsilon."""
    frames = []
    for path in sorted(DATA.glob("*_v*.csv")):
        frame = pd.read_csv(path, dtype={"probe": str})
        frame["collection"] = path.stem
        frames.append(frame)
    peaks = pd.concat(frames, ignore_index=True).fillna({"exclude_reason": ""})
    films = pd.read_csv(DATA / "film_metadata.csv")
    merged = peaks.merge(films, on=["series", "Solvent"], how="left", validate="many_to_one")
    targets = merged[merged.host.notna()]
    if len(targets) != len(films) or targets.epsilon.notna().any() or targets.duplicated(["series", "Solvent"]).any():
        raise ValueError("Each film must match exactly one blank-epsilon peak")
    return merged


def benchmark(standard=True, exclude=(), data=None, *, electronic=False):
    """Return series fits and held-out predictions. Exclusions remain diagnostic targets."""
    raw = published() if data is None else data
    eligible = raw.epsilon.notna()
    if "exclude_reason" in raw:
        eligible &= raw.exclude_reason.fillna("").eq("")
    rows = raw.loc[eligible].copy()
    lookup = _lookup()
    rows["solvent"] = rows.Solvent.str.strip().str.casefold().map(
        {k: v[0] for k, v in lookup.items()})
    if rows.solvent.isna().any():
        raise ValueError("Unregistered calibration solvent")
    if rows.duplicated(["series", "solvent"]).any() or (rows.groupby("series").source.nunique() != 1).any():
        raise ValueError("Use unique series IDs and one peak per solvent")
    if not rows.unit.isin(["nm", "eV"]).all() or not (
        np.isfinite(rows[["peak", "epsilon", "nr"]]) & (rows[["peak", "epsilon", "nr"]] > 0)
    ).all().all():
        raise ValueError("Invalid unit, peak or solvent constants")
    if standard:
        rows = standardize(rows)
    if electronic:
        from .dispersion import dispersion
        indices = {r["name"]: r["n_inf"] for r in dispersion()}
        rows["nr"] = rows.solvent.map(indices).fillna(rows.nr)
    rows["energy"] = np.where(rows.unit == "nm", 1240 / rows.peak, rows.peak)
    rows["x"] = 2*(rows.epsilon-1)/(rows.epsilon+1) - (rows.nr**2-1)/(rows.nr**2+1)
    rows["training"] = ~rows.solvent.isin(exclude)
    fits, points = [], []
    for series, group in rows.groupby("series"):
        x, y, use = (group[c].to_numpy() for c in ("x", "energy", "training"))
        if use.sum() < 3 or np.ptp(x[use]) < 1e-10:
            continue
        # Same unweighted model as visualization.characterize, solved linearly.
        design = np.column_stack([np.ones(len(x)), -x])

        def fit(mask):
            return np.linalg.lstsq(design[mask], y[mask], rcond=None)[0]

        params = fit(use)
        residual = y - design @ params
        total = np.sum((y[use] - y[use].mean())**2)
        r2 = 1 - residual[use] @ residual[use] / total if total > 1e-20 else np.nan
        error = np.full(len(x), np.nan)
        outside = np.zeros(len(x), dtype=bool)
        for i in range(len(x)):
            train = use.copy()
            train[i] = False
            if train.sum() < 3 or np.ptp(x[train]) < 1e-10:
                continue
            outside[i] = not x[train].min() <= x[i] <= x[train].max()
            error[i] = 1000 * (y[i] - design[i] @ fit(train))
        valid = use & np.isfinite(error)
        mae = np.abs(error[valid]).mean() if valid.any() else np.nan
        variance = residual[use] @ residual[use] / (use.sum() - 2)
        mean = x[use].mean()
        chi_var = variance / np.sum((x[use] - mean)**2)
        fits.append(dict(series=series, probe=str(group.probe.iloc[0]) if "probe" in group else series,
                         chi_err=np.sqrt(chi_var), E_vac_err=np.sqrt(variance/use.sum() + mean**2*chi_var),
                         source=group.source.iloc[0], n=use.sum(),
                         E_vac=params[0], chi=params[1], R2=r2, scored=valid.sum(), MAE_meV=mae,
                         **_scores(y[use], error[use]/1000)))
        points.append(group.assign(residual_meV=1000*residual, error_meV=error,
                                   absolute_meV=np.abs(error), extrapolation=outside))
    if not fits:
        raise ValueError("No series has three usable calibration solvents")
    return pd.DataFrame(fits), pd.concat(points, ignore_index=True)


def solvent_stats(points):
    """One vote per scored series within a solvent. Count distinct source groups."""
    valid = points.dropna(subset=["error_meV"])
    stats = valid.groupby("solvent").agg(
        series=("series", "size"), sources=("source", "nunique"),
        median_abs_meV=("absolute_meV", "median"), bias_meV=("error_meV", "median"),
        mean_meV=("error_meV", "mean"), sd_meV=("error_meV", "std"),
        MAE_meV=("absolute_meV", "mean"), extrapolations=("extrapolation", "sum")
    ).sort_values("median_abs_meV", ascending=False)
    stats["S_meV"] = ((stats.mean_meV - stats.bias_meV).abs() +
                      stats.sd_meV + stats.bias_meV.abs()).where(stats.sources >= 3)
    return stats
