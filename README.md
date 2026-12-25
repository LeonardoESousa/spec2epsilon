# spec2epsilon - Estimate dielectric constants from fluorescence spectra


[![made-with-python](https://img.shields.io/badge/Made%20with-Python-1f425f.svg?style=plastic)](https://www.python.org/)
[![maint](https://img.shields.io/maintenance/yes/2026?style=plastic)]()
[![commit](https://img.shields.io/github/last-commit/LeonardoESousa/suscs?style=plastic)]()


## Cite as

[Bueno, Fernando Teixeira, Pedro Henrique de Oliveira Neto, and Leonardo Evaristo de Sousa. "Determining Static Dielectric Constants from Fluorescence Spectra." The Journal of Physical Chemistry Letters (2026).](https://doi.org/10.1021/acs.jpclett.5c03806)

## How to install it?

`pip install spec2epsilon`

## How to use it?

Once installed, use the command:

`spec2epsilon`

The application will open in your browser.


<img src="examples/figures/Picture4.png" alt="Alt Text" width="2000">


## Input files

For calibration, upload just solvent names and fluorescence peaks. This works
in both the dashboard and `spec2epsilon.analysis`. Download a template from
Results or the full reference table in **Solvent atlas → Data & constants**.

```csv
Solvent,Probe
CyH,440
Tol,463
EtOAc,539
THF,543
DMF,617
```

Omit the epsilon column to look up all ε values. Omit nr or leave individual
nr cells blank to look up refractive indices. Aliases ignore case and outer
spaces. Supplied numbers take precedence. Include both columns for custom
media and leave only epsilon blank for a prediction target. Unknown names
requiring lookup produce an error. For example, the original format still works.

```csv
Solvent,epsilon,nr,Molecule_name
CyH,2.0165,1.4262,440
Tol,2.3800,1.4969,463
Diox,2.2099,1.4224,485
EtOAc,6.0200,1.3724,539
THF,7.5800,1.4072,543
CHCl3,4.8100,1.4458,552
Ace,20.700,1.3586,597
DMF,37.219,1.4305,617
PS,,1.5500,465
PMMA,,1.5500,535
Zeonex,,1.5500,449
CBP,,1.5500,504
```

The **solvent** column identifies the solvents and materials where fluorescence has been measured.

The **epsilon** column contains the static dielectric constant for known solvents. 
Rows that include **epsilon** values are used for the characterization of the molecule (calculation of $E_{vac}$ and $\chi$).  
Rows where **epsilon** is missing are interpreted as materials for which the inference procedure will be applied.  

The **nr** column contains the refractive index of each sample.

The **Molecule_name** column contains the peak of fluorescence spectra as measured in the different solvents/environments. Values may be provided in eV or nm. The column name should identify the molecule.
It is also possible to include more than one **Molecule_name** column in the same file, allowing characterization or inference for multiple molecules in parallel.

Examples of input files can be found in here [here](https://github.com/LeonardoESousa/spec2epsilon/tree/main/examples). These files can be uploaded to the application.


## Characterization and Inference

<img src="examples/figures/Picture1.png" alt="Alt Text" width="2000">

Once the csv files are uploaded, the application will fit the characterization data and show the computed values for the vacuum emission energy, the solvatochromic susceptibility and the $R^2$ of the fit. The list of selected solvents is shown on the top.


Further below, inferred $\epsilon$ values for data points with no declared $\epsilon$ are shown along with their uncertainty interval.  In the data tab, input data can be edited as well. 

<img src="examples/figures/Picture2.png" alt="Alt Text" width="2000">

## Tutorial

The csv file can be uploaded to the application. Alternatively, one may use the api. A tutorial is provided [here](https://github.com/LeonardoESousa/spec2epsilon/tree/main/examples/tutorial.ipynb).
## Solvent atlas

Start the app without an upload or open **Solvent atlas** after loading a CSV.
The Data tab can apply the literature constants after editing. This is opt-in and
leaves blank ε targets and unknown names alone. Check aliases before using it.

```python
from spec2epsilon.atlas import published, benchmark, solvent_stats, standardize
fits, predictions = benchmark(standard=True, exclude=["1,4-Dioxane"])
print(solvent_stats(predictions))
```

The unconstrained least-squares model uses 1240/λ in eV, as in the main app.
R² is in-sample. Each prediction refits the series without the test solvent
and requires at least three remaining solvents spanning distinct x values.
An excluded solvent is still tested but never used for training or overall MAE.
Series with fewer than three usable training points are skipped. Unscorable
folds are blank. A positive signed error is bluer than predicted. The median
of per-series MAEs weights series equally. Source groups can share measurements,
including FR0 and Pro/Prodan, so the counts do not measure independence.
The benchmark does not validate inverse ε estimates or select solvent exclusions.

For a complete set of held-out predictions, Q² = 1 − PRESS/SST, where SST
uses the full training mean. The emission reliability labels are heuristic
(strong ≥0.8, moderate ≥0.5, weak below 0.5). Constant responses and incomplete
folds are unrated. In uploaded data, aliases for the same solvent are held out
together. The API adds Q2, CV_MAE_meV and reliability to the fit table.
Inspect the sign and precision of χ separately before inverse prediction.

For solvents with ≥3 source groups the exploratory score S in meV adds the
absolute mean–median difference, sample standard deviation and absolute
median of signed held-out errors. Smaller values indicate better consistency.
Compare the interpolation-only results before inferring solvent-specific effects.

### Data credit and conventions

Leonardo Evaristo de Sousa (2026), [Supporting Data for Determining Static
Dielectric Constants from Fluorescence Spectra](https://doi.org/10.11583/DTU.30762743.v1),
Technical University of Denmark, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
This data license applies to the adapted CSVs separately from the MIT software.
[Method paper](https://doi.org/10.1021/acs.jpclett.5c03806).

The 12 CSVs in Emission_Data.zip (MD5 f15cc9848e92ba803f29c8f41c0fdbcc)
were reshaped to one row per nonempty peak. D01–D12 follow sorted filenames.
The deposit describes 40 molecules but contains 38 series. Header whitespace
and wavelength suffixes were stripped. The 1-Mes source typo was corrected
from anie.20245158 to anie.202405158. Other references are as deposited.
DCM2 concentration targets are interpreted as eV. Other peaks are in nm.
Blank ε rows (films and cells) are archived separately from the fit population.

The DCM2 citation punctuation was restored to 10.1016/S0009-2614(98)00168-7.
The two DCM2 article DOIs are retained as a single source group.

N01 is the earlier project transcription of nine solution maxima from
[Samsonova et al., Optics and Spectroscopy 116, 72–76 (2014)](https://doi.org/10.1134/S0030400X14010196).
The original project constants are retained for comparison. The DMPA label
is unresolved, so this row is excluded in both modes. Ethanol and water
are included by default. Assess hydrogen bonding using the test-only control.

### Solvent references

The offline lookup uses Winget et al., [Minnesota Solvent Descriptor Database](https://comp.chem.umn.edu/solvation/mnsddb.pdf)
(6 January 2026 revision), columns ε and n (nominal 298 and 293 K respectively,
D line for n). Consult its footnotes for individual temperature exceptions and
the DMSO correction. The compilation provides a URL rather than a DOI.
For triacetin use ε = 7.2 at 20 °C from Dean’s Handbook of Organic Chemistry,
2nd ed., Table 4.10, and the project value 1.430 within the
[reported nD20 range 1.429–1.432](https://www.sigmaaldrich.com/US/en/product/sial/74103).
Hexane and dioxane refer to n-hexane and 1,4-dioxane. These defaults do
not establish the experimental conditions of the peak measurements.
Prefer measured constants for other temperatures or compositions.

### Adding published data

Add a new UTF-8 file matching spec2epsilon/data/*_v*.csv with the same header
as dtu_v1.csv. Assign globally unique series IDs per source, probe and band.
Include citation, license, experimental conditions and transformations here.
Use a DOI in source, nm or eV in unit, and a single peak per series and solvent.
Check for overlap with earlier collections. Keep only one active version of
each collection. Register new solvent aliases and constants in solvents.csv,
document the source and version any change to existing working values.
Run `python -m unittest discover -s tests` and inspect the atlas before release.
