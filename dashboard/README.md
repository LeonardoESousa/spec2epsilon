# Browser dashboard

Open [index.html](../docs/index.html) locally or serve it over HTTPS. No Streamlit installation is needed. The phone interface supports a single emission series with solvent names and peaks, using reference constants. Use the Python package for multiple probes.

## Fit uncertainties and NEMO

Characterization and Probe fits report ±1 standard error for each parameter.
The least-squares covariance uses the residual sum of squares divided by
the number of selected solvents minus two to estimate the residual variance.
Download the current fit as a NumPy file for `nemo -c output.log fit.npy`,
substituting the downloaded filename. The file includes the full covariance
in (χ, E_vac) order. Export is disabled for singular covariance matrices.
Only open files you trust because NEMO uses pickle to load the dictionary.

## Film permittivity

In Characterization, fit at least three selected reference solvents with
`Solvent,Probe` or `Solvent,epsilon,nr,Probe`. The latter accepts custom
constants and interprets rows with empty epsilon as films. Calibration
peaks above 100 are wavelengths in nm. Other peaks are energies in eV.
Quote names containing commas.

Enter a peak and refractive index for each film, or import `Film,nm,nr`
or `Film,eV,nr`. The prefilled Nile Red films are illustrative. Results
update when you change the selected solvents. Download Results CSV to
keep the input, fit parameters, selection, estimates and rejection rates.

For E = 1240/λ in eV and n = 1, compute w = [(E_vac − E)/χ + α₁(nᵣ²)]/2,
then ε = (1 + w)/(1 − w). The browser generates 10,000 seeded, correlated
Gaussian draws of the fitted intercept and χ using the least-squares
covariance. Each film uses the same draws. Only α₁(nᵣ²) ≤ w < 1 is
accepted. The median and 16th and 84th percentiles are conditional on
acceptance. Each draw must also have positive χ and nᵣ ≥ 1. Draw the
film energy using residual regression scatter and the extra peak error
added in quadrature. Draw the film index independently and use the same
sampled index for inversion and the bound. The shared controls default
to illustrative standard deviations of 10 meV and 0.02 in nᵣ. These
are sensitivity assumptions, not measured errors. Zero removes the
corresponding extra term. Solvent constants remain fixed. Systematic
solution-to-film differences and model bias are unquantified.
Rejection is a conditioning diagnostic. χ within two standard errors of
zero is labeled for information and carries no separate penalty.

## Film atlas

Use the combined example in Film atlas for multi-probe comparisons.
The first three columns are `Solvent,epsilon,nr`. Follow them with one
column per probe. Leave epsilon empty only on film rows and leave missing
peaks empty. Match hosts by composition and give distinct blends distinct
names. Use one refractive index per row. Uploaded data stay local and
are analyzed separately from the published collection. The calibration
selection here uses atlas defaults or all solvents, independently of
manual changes in Characterization.

Direct ε is the inversion at the fitted coefficients, before applying
the physical constraint. A response at or above one has no finite physical
inverse. Compare direct estimates and rejection rates before interpreting
the spread of accepted medians. The same host label does not guarantee
matched loading, morphology, local environment or preparation.

### How the exploratory host estimate works

Select one host. Use the common nᵣ field to test a shared refractive index.
The default uses the value on each row. Tap an underlined warning or verdict
for details, or focus it and press Enter. Close with the button or Escape.

1. Work with direct α = [(E_vac − E)/χ + α₁(nᵣ²)]/2 before truncation.
   Require at least four calibration solvents, positive holdout slopes,
   some physical draws and finite nonzero
   prediction error. A direct value below the physical floor can contribute
   as a noisy observation. Filtering before weighting can bias the estimate.
2. Use the larger of the held-out α RMSE and the regression prediction
   standard error s√[1 + 1/N + (x − x̄)²/Sxx] / (2χ), where s is residual
   standard deviation in eV. Add the extra film peak error divided by 2χ in quadrature. The index is shared across probes and propagated after weighting.
3. For each probe use the median α across preparations. Use the largest
   squared error plus mean squared deviation from that median as variance.
   Multiple samples sharing a calibration do not add independent votes.
4. Use inverse variance weights with a DerSimonian–Laird between-probe
   variance component. Draw the combined α from its Gaussian approximation,
   propagate a shared index deviation and condition once on the physical
   region using the largest sampled floor. Use one median index per probe
   for the shift in optical response. With one validated film, use its
   own nonlinear conditional distribution. Label single probes explicitly.
   Without physical draws, return no estimate. Leave-one-probe-out checks
   use the same physical conditioning. Exported weights split a probe's
   contribution across preparations for display.
5. Flag a pair differing by over twice the square root of the sum of their
   variances. Flag a red shift across the available dye mass endpoints.
   These are exploratory checks. Related probes can have correlated errors.
   Neither a disagreement nor a loading trend proves aggregation. Compare
   spectra, loading series, preparation and independently measured nᵣ.

## GitHub Pages

In Settings → Pages, select Deploy from a branch, gh-pages and / (root), then Save. Only the generated HTML is required. Check the URL displayed in Settings. Peak fitting runs in JavaScript on the device. Python builds the published benchmarks and recommendations ahead of time. The header shows the package version imported by the builder (rather than the latest PyPI release); the Python service imports the version when it starts.

After adding data under spec2epsilon/data, classify each new reference solvent in the protic column. From the repository root run

```sh
python -m pip install -r dashboard/requirements.txt
python -m dashboard.build
python -m unittest discover -s tests
```

Commit docs/index.html with the data updates on solvent-atlas. Publish the exact same file as index.html at the root of gh-pages, retaining .nojekyll.

## Python service

Connect the GitHub branch to a Render Web Service. Use the repository root and Python 3.12. Build with `pip install -r dashboard/requirements.txt` and start with `uvicorn dashboard.server:app --host 0.0.0.0 --port $PORT`. For local use run `python -m uvicorn dashboard.server:app` and visit http://127.0.0.1:8000/. The service serves the same interface, rebuilds the reference results at startup and computes user fits using the package benchmark. It sends selected calibration solvent names, constants and energies to POST /fit. The application does not save submitted data or add them to the atlas. Use the standalone file for private measurements.

## Calibration and recommendation rules

Characterization in the browser and Streamlit starts with literature-based
recommendations. Physical exclusions flag protic solvents. Data-driven exclusions are recomputed from the published measurements when rebuilding the dashboard. Users can restore individual points. The sensitivity table
shows how adding one unchecked solvent or removing one checked solvent changes
χ and E_vac. A refit requires at least three remaining points. Uploaded data
never enter the published reference set. The Python analysis API continues
to respect the supplied data and ignore_list without silently filtering them.

The atlas retains eligible protic measurements to assess the model. Protic
solvents start unchecked because the electrostatic model omits specific
hydrogen bonding. This physical rule applies even to unmeasured reference
solvents. For an aprotic candidate, start from aprotic measurements only.
First identify empirical exclusions among aprotic solvents. Remove those
from both sides of the protic comparisons. For one protic candidate,
add just that solvent to the retained aprotic set.
The joint comparison adds all protic solvents at once. The with_all_*
columns repeat these tests including all aprotics. Evidence applies the
same empirical rule to every candidate. The physical default is separate.

For each eligible series, hold out every remaining solvent in turn and
refit with and without the candidate, requiring three distinct remaining
training solvents. Infer α₁ = [(E_vac − E)/χ + α₁(nᵣ²)]/2 without clipping.
A singular fold or |χ| ≤ 1e−10 eV invalidates the pair for the series.
Compute mean absolute error against the known (ε − 1)/(ε + 1). Subtract
the reduced MAE from the full MAE, then take medians within each DOI group
and across groups. The separate emission column uses the same folds.

An empirical exclusion requires at least three groups, at least two thirds
with positive gains and a median gain strictly above 0.005. Fewer groups
mean limited data. Review flags a positive gain or two-thirds wins below
the full threshold. Other candidates remain selected. These are exploratory
rules. Evidence from multiple papers or related compounds may overlap.

## Shared response denominator

The Denominator tab profiles αₙ(z) = (z − 1)/(z + n) in both the static
and optical terms. For every candidate and each held-out point it estimates
a separate intercept and slope for that series on the remaining solvents.
A series needs four distinct solvents. To keep the inverse score comparable
across candidates, convert the inferred t = αₙ(ε) to
α₁ = (1 + n)t / [2 + (n − 1)t]. No physical clipping is applied. The
outside column counts t outside [0, 1). This check does not impose ε ≥ nᵣ².
Near singular inversions can yield extreme errors. The scan covers 0 to
1 inclusive in steps of 0.01. The fitted n is dimensionless and distinct
from nᵣ. Production fits keep n = 1.

Each objective averages absolute errors over solvents, then equally over
series within DOI groups, then equally over groups. For nested validation
select n without the test group and evaluate its within-series solvent
holdouts. This tests transfer of the shared parameter conditional on the
chosen solvent filter. It does not validate the filter itself. The 2.5th
and 97.5th percentiles of 2,000 source-group bootstrap optima indicate
sensitivity to this collection. The bootstrap treats source groups as
independent, which is approximate when measurements recur.

Reproduce the recommended scan from the repository root with

```python
from spec2epsilon.atlas import benchmark
from spec2epsilon.advice import exclusions, recommendations
from spec2epsilon.denominator import profile

_, points = benchmark()
report = recommendations(points)
sample = points[~points.solvent.isin(exclusions(report))]
summary, curve, folds = profile(sample)
print(summary)
```

### Comparing with electrical measurements

The Film atlas opens with a shared logarithmic ε scale for the contributing
preparations in each host. Select one host for a closer look. Where no
pooling is possible, the single-host view shows available individual
predictions. Medians and central 68% intervals use accepted draws, while
the dashed line shows the conditioned host estimate. The two can
therefore differ even when the displayed medians agree.

The purple lines come from `spec2epsilon/data/film_permittivity.csv`.
Literature CSV exports conditions, source URL, DOI where available and reported uncertainty.
These are independent literature values. TCTA is a 5 mol% FIrpic blend and the PMMA value of 3.3 is tabulated without a specified frequency.
They never enter fits, weighting or bounds. Only exact published host labels
are matched. No match is inferred for uploaded films or PS blends.
The RS420 value is grade-specific and lies below the E48R optical
floor of 1.528². Compare sample grades and measured optical indices before
attributing that difference to the model.

### Effect of the optical index

**Optical inputs** applies to published films. Visible uses film_indices.csv
at 632.8 nm and the selected solvent constants. Original retains the film
indices from the deposit. Electronic-limit modes change the film, the
calibration, or both. Each solution peak gets a new x before refitting.
A user override takes priority for film n. Results CSV includes film source,
wavelength or infinity, DOI and the number of substituted calibration inputs.
Characterization can opt into the same solvent lookup. CSV values take
priority. Other solvent views retain their original definitions.

The [dispersion table](../spec2epsilon/data/dispersion.csv) covers six
reference hosts and 28 of 40 solvents. See the [calculation](../spec2epsilon/dispersion.py).
Rows marked formula follow the public-domain [refractiveindex.info database](https://github.com/polyanskiy/refractiveindex.info-database)
parameter order and give wavelength range endpoints in µm. For Sellmeier
1 and 2, retain only electronic poles below 400 nm and add their strengths
to the constant in n². Formula 5 gives the intercept in n, formula 3 in n²
after dropping the empirical IR term. This is a clamped-nuclei estimate.
Evaluating the entire infrared response at zero frequency would include
nuclear motion.

Cauchy rows give paired wavelengths and indices. Fit n against 1/λ² with
degree 1 for short visible ranges and degree 2 for the broader polymer and
CBP spectra and seven-line NBS reference. Use the intercept. CBP and TCTA
use perpendicular components for comparison with through-film measurements.
Figure readings are approximate, especially TCTA with a short fit window.
Digits in exports support reproducibility and do not imply accuracy. Pure
PS serves as a proxy for PS blends. Unmatched solvents retain their input
values. Under default film rules these are 1,2-dichloroethane and
2-methyltetrahydrofuran. No material is fitted to the electrical targets.

With all published hosts selected, expand the agreement panel. Each host
counts once after averaging listed ε values without precision weighting.
These descriptive targets mix grades and frequencies. DPEPO and TCTA
use only SiAz. TCTA has a different guest in the reference sample and
lacks a matched 632.8 nm curve. A missing deposited n does not remove a
host from the four optical scenarios. At default settings six-host MAE is
0.622 direct, 0.621 conditioned visible, 0.576 film-only extrapolation,
0.639 solvent-only and 0.590 both. These comparisons do not validate the
assumed errors. For the five matched curves visible to both gives
0.621 to 0.602. Run `node tests/film_prediction.cjs` after rebuilding.

For paired emission cross-validation use the same exclusions in both runs.

```python
from spec2epsilon.atlas import benchmark
from spec2epsilon.advice import exclusions, recommendations

omit = exclusions(recommendations(benchmark()[1]))
for electronic in (False, True):
    fits, points = benchmark(exclude=omit, electronic=electronic)
    print(points.loc[points.training, "absolute_meV"].mean())
```
