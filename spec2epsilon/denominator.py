"""Profile a common response denominator with separate linear fits per series."""
import numpy as np
import pandas as pd

GRID = np.arange(101) / 100


def _validate(grid):
    grid = np.asarray(grid, dtype=float)
    if grid.ndim != 1 or not np.isfinite(grid).all() or np.any((grid < 0) | (grid > 1)):
        raise ValueError("Denominator n must be in [0, 1]")
    return grid


def losses(g, grid):
    """Vectorized leave-one-solvent-out fits by exact deletion of sufficient statistics."""
    e, opt, y = g.epsilon.to_numpy(), g.nr.to_numpy()**2, g.energy.to_numpy()
    k = _validate(grid)[:, None]
    optical = (opt-1)/(opt+k)
    x = 2*(e-1)/(e+k)-optical
    n = len(y)-1
    def other(a):
        return a.sum(axis=-1, keepdims=True)-a
    xm, ym = other(x)/n, other(y)/n
    with np.errstate(divide="ignore", invalid="ignore"):
        chi = (n*xm*ym-other(x*y))/(other(x*x)-n*xm*xm)
        pred = ym + chi*(xm-x)
        t = ((ym+chi*xm-y)/chi + optical)/2
        # Transform inferred alpha_k to alpha_1, common across all candidates.
        alpha = (1+k)*t/(2+(k-1)*t)
        inv = abs(alpha-(e-1)/(e+1))
        inv[abs(chi)<1e-10] = np.inf
    return np.stack([inv.mean(axis=1), 1000*abs(pred-y).mean(axis=1),
                     ((t < 0) | (t >= 1)).mean(axis=1)], axis=1)


def profile(points, grid=GRID):
    """Equal weights for DOI groups, then equal weights for series within a group."""
    groups = {}
    grid = _validate(grid)
    if 1 not in grid:
        raise ValueError("Include n = 1 for the baseline")
    for _, g in points.groupby("series"):
        if len(g) >= 4:
            groups.setdefault(g.source.iloc[0], []).append(losses(g, grid))
    if len(groups) < 2:
        raise ValueError("Need at least two source groups")
    curves = np.stack([np.mean(v, axis=0) for v in groups.values()])
    avg = curves.mean(axis=0)
    baseline = np.flatnonzero(grid == 1)[0]
    result = dict(series=sum(map(len, groups.values())), sources=len(groups),
                  outside=float(avg[baseline, 2]))
    folds = []
    rng = np.random.default_rng(42)
    # Source-level resampling retains series from a common paper together.
    weights = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=2000)
    for j, key in enumerate(("alpha", "emission")):
        scores = np.where(np.isfinite(curves[:, :, j]), curves[:, :, j], np.inf)
        best = int(scores.mean(axis=0).argmin())
        chosen = np.array([np.delete(scores, i, axis=0).mean(axis=0).argmin()
                           for i in range(len(groups))])
        held = scores[np.arange(len(groups)), chosen]
        # Treat singular grids as ineligible, even if a resample omits that source.
        safe = np.isfinite(scores).all(axis=0)
        boot = grid[safe][(weights @ scores[:,safe]).argmin(axis=1)]
        delta = weights @ (held-scores[:, baseline])/len(groups)
        result[key] = dict(bootstrap=np.percentile(boot,[2.5,97.5]).tolist(),
                           delta_range=np.percentile(delta,[2.5,97.5]).tolist(),n=float(grid[best]), baseline=float(avg[baseline,j]),
                           minimum=float(avg[best,j]), nested=float(held.mean()),
                           low=float(grid[chosen].min()), high=float(grid[chosen].max()),
                           wins=int((held < scores[:, baseline]).sum()),
                           outside=float(avg[best,2]))
        for i, source in enumerate(groups):
            folds.append(dict(source=source, metric=key, n=grid[chosen[i]],
                              baseline=scores[i,baseline], held=held[i]))
    return result, pd.DataFrame(dict(n=grid, alpha=avg[:,0], emission=avg[:,1],
                                    outside=avg[:,2])), pd.DataFrame(folds)
