"""Electronic long-wave indices. Formula IDs follow refractiveindex.info."""
import csv
from pathlib import Path
import numpy as np


def cauchy(row, inverse_square=0):
    wavelength = np.array(row['wavelengths_um'].split(), float)
    samples = np.array(row['parameters'].split(), float)
    degree = int(row['model'][-1])
    fit = np.polyfit(wavelength**-2, samples, degree)
    return float(np.polyval(fit, inverse_square))


def intercept(row):
    params = np.array(row['parameters'].split(), float)
    model = row['model']
    if model in ('Cauchy1', 'Cauchy2'):
        return cauchy(row)
    if model in ('formula 1', 'formula 2'):
        # Sellmeier strengths for UV poles only. Formula 2 lists squared wavelengths.
        poles = params[2::2]
        uv = (poles > 0) & (poles < (0.4 if model == 'formula 1' else 0.16))
        return np.sqrt(1 + params[0] + params[1::2][uv].sum())
    if model == 'formula 5' and all(params[2::2] < 0):
        return params[0]
    if model == 'formula 3':
        # Modified Cauchy for n². Suppress the positive-power IR correction.
        return np.sqrt(params[0])
    raise ValueError(model)


def dispersion():
    """Each formula row stores range endpoints, each Cauchy row paired samples."""
    with (Path(__file__).parent / 'data/dispersion.csv').open(encoding='utf8') as stream:
        return [dict(row, n_inf=round(float(intercept(row)), 5)) for row in csv.DictReader(stream)]
