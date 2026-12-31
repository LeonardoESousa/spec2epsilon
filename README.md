# spec2epsilon - Estimate dielectric constants from fluorescence spectra


[![made-with-python](https://img.shields.io/badge/Made%20with-Python-1f425f.svg?style=plastic)](https://www.python.org/)
[![maint](https://img.shields.io/maintenance/yes/2026?style=plastic)]()
[![commit](https://img.shields.io/github/last-commit/LeonardoESousa/suscs?style=plastic)]()


## Cite as

[Bueno, Fernando Teixeira, Pedro Henrique de Oliveira Neto, and Leonardo Evaristo de Sousa. "Determining Static Dielectric Constants from Fluorescence Spectra." The Journal of Physical Chemistry Letters (2026).](https://doi.org/10.1021/acs.jpclett.5c03806)

Use [the GitHub Pages dashboard](https://leonardoesousa.github.io/spec2epsilon/) or open [the standalone HTML](docs/index.html) in a browser after downloading it.
The [dashboard guide](dashboard/README.md) covers film ε prediction,
physical and data-driven exclusions, and the denominator scan over [0, 1].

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
Characterization or the full reference table in **Solvent atlas → Data & constants**.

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
See the [browser dashboard](dashboard/README.md) for paired inverse-response
validation, calibration defaults, parameter sensitivity and the denominator
scan. Reference emission fits include all eligible solvents by default.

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
are retained for diagnostics and initially unchecked for characterization.

### Film measurements

Film atlas defaults to the [host refractive indices](spec2epsilon/data/film_indices.csv)
at 632.8 nm. Switch to **Original atlas values** to reproduce the deposited
indices described below. An index entered for a single host overrides the film
index in every mode. The **n∞** options refit published solution series,
extrapolate film indices, or do both. The Characterization checkbox affects
only solvent lookups. Explicit indices and raw data stay unchanged.
See [methods and paired validation](dashboard/README.md#effect-of-the-optical-index)
and [dispersion inputs with DOIs](spec2epsilon/data/dispersion.csv).

- [Sultanova et al.](https://doi.org/10.12693/APhysPolA.116.585) measured
  PS (1.587), PMMA (1.489) and Zeonex E48R (1.528) on polymer specimens.
- [Aulika et al.](https://doi.org/10.1016/j.omx.2025.100419) used ellipsometry
  on evaporated films. We take CBP (1.80), DPEPO (1.65) and TCTA (1.83)
  from the quartz column in [Paulsone et al., OPAL 2025, Table 1, p. 90](https://www.sensorsportal.com/OPAL_2025/OPAL_2025_Proceedings.pdf#page=91).
- PS/CA blends use pure PS as a proxy based on the small variation
  [reported for this series](https://doi.org/10.1063/1.4799338).
  No preparation-specific values are assigned to neat 4CzIPN controls.

[Film metadata](spec2epsilon/data/film_metadata.csv) joins the original blank-ε
rows by series and target label. Only explicitly annotated films enter Film atlas.
The deposit supplies the emission peaks and assumed nᵣ = 1.55. Loading values
for 1-Mes follow Fig. 3 of the method paper. Film sources include
[PS and PMMA](https://doi.org/10.1002/anie.202405158),
[Zeonex and CBP](https://doi.org/10.1021/acs.jpcc.4c05319), and
[DCM2 in PS with varying camphoric anhydride](https://doi.org/10.1103/PhysRevLett.91.247403)
with [loading reported by the authors](https://www.rle.mit.edu/media/pr146/pr146_ch26_Bulovic.pdf).
Only 0% CA shares the PS group. Deposited DCM2 energies are retained even
where the rounded article endpoints differ. Original film DOI is stored
separately from solution calibration provenance.

### Recovered solution and host data

[Additional measurements](spec2epsilon/data/recovered_v1.csv) retain the
existing solution series identifiers. A blank ε is a target. Film rows
carry the film DOI, which can differ from the calibration DOI.

- [D10 supplement, Table S1](https://doi.org/10.1021/jz9003685.s001).
  Prodan (Pro), FR0 and FR8 in ethanol, methanol and water. Keep the
  unusual FR8 water maximum of 472 nm flagged for review. Reference constants
  come from the atlas. Do not copy these rows into other Prodan series.
- [Nile Red, Table 3](https://doi.org/10.3762/bjoc.15.248). Six PMMA films,
  two molar masses and three casting solvents, excited at 500 nm. Convert
  reported wavenumbers to nm as 10⁷/ν. Use the paper's assumed nᵣ = 1.49.
- [NBN derivatives, Table 2](https://doi.org/10.1039/d6sc06593g).
  Prompt fluorescence only, 1 wt% in Zeonex and 10 wt% in DPEPO. Zeonex
  uses the 1-Mes assumption in original mode. DPEPO then needs a manual
  index. At most three usable solution points per calibration.
- [DCJTB, abstract and conclusions](https://doi.org/10.1016/j.solener.2015.03.012).
  PMMA luminescent solar concentrators L3 and L5. These are comparison
  samples with a different preparation from the spin-coated films. Dye
  mass in mg is not a mass fraction. Assume nᵣ = 1.49 as in the Nile Red
  study. Compare the host estimate without DCJTB before transferring it
  to a thin film.

### Recent projects

[Recent project measurements](spec2epsilon/data/recent_projects_v1.csv)
include 48 published solution maxima from 13 compounds. Rows with an
exclude_reason remain available for inspection. Constants use atlas
defaults. ACS supplementary information is CC BY-NC 4.0. Original
tables, bands, PLQY and quality flags accompany the measurements.

- P01, [Aota et al.](https://doi.org/10.1021/jacs.6c12459),
  [Table S3a–d](https://doi.org/10.1021/jacs.6c12459.s007).
  Use the long-wave band of 1–3. Archive the unmatched DMF band of 3
  and short-wave control 4. Weak bands remain flagged.
- P02, [Aota et al.](https://doi.org/10.1021/cbe.6c00141),
  [Table S1](https://doi.org/10.1021/cbe.6c00141.s002).
  Monomer 1 only. P01 and P02 are chemically related. Both tables
  report PLQY as fractions, converted here to percent.
- P03, [Wierzba et al.](https://doi.org/10.1039/d6sc06593g), Table 1.
  Archive 9a, 9b and 8b in THF due to near-quenching. The remaining
  three-point controls have no leave-one-solvent-out score. Two points
  for 8b are retained without a fit.

### Additional literature series

[The literature table](spec2epsilon/data/literature_v1.csv) records the source
DOI and table on every row. It contains 86 primary solution measurements,
84 eligible for reference analysis. A secondary peak never gets a second vote.

- L01, [J. Org. Chem., Table 1](https://doi.org/10.1021/jo0616660).
  PRODAN, compound 12 and Anthradan (13), 12 solvents each. PRODAN entries
  are compiled from its references [2](https://doi.org/10.1021/bi00581a025),
  [23](https://doi.org/10.1111/j.1751-1097.1993.tb04921.x) and
  [3d](https://doi.org/10.1021/jp036013r), tracked by original_doi.
  The 480 nm entry uses 2-propanol per footnote d despite the row heading
  1-propanol. Compounds 12 and 13 use 1-propanol. Treat the compilation as one group. Some probes recur in
  the DTU collection. The table gives polarity functions, so the atlas
  supplies ε and nᵣ.
- L02, [Sabek et al., RSC Advances, Table 1](https://doi.org/10.1039/D0RA08433F).
  MOT and DMAT, 16 solvents each. Store first-listed maxima with parenthetical
  peaks in secondary_nm. Archive aqueous rows because of multiple bands and
  biexponential decays. Reference constants are used. The article is
  [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/).
- L03, [RSC Advances, Table 4](https://doi.org/10.1039/C9RA01275C).
  Compound 2, eight solutions. Use the article ε and reference nᵣ in source mode.
- L04, [Beilstein J. Org. Chem., Table 1](https://doi.org/10.3762/bjoc.15.248).
  Nile Red, ten solvents. Convert the fluorescence wavenumber to nm by
  10⁷/ν and retain the original value alongside article ε and nᵣ. The hexane
  entry uses the reported midpoint of vibronic maxima. Keep this series
  separate from N01.

The [additional solvent series](spec2epsilon/data/solvatochromism_v1.csv)
include 221 eligible peaks and four archived observations. The source table
and DOI accompany each row. Constants come from the reference lookup unless
specified in the constants_origin column.

| Series | Source and table | Emission data and selection |
| --- | --- | --- |
| L05 | [10.1039/D0RA05949H](https://doi.org/10.1039/D0RA05949H), 1 | TEDG measured fluorescence maxima |
| L06 | [10.3390/molecules29133016](https://doi.org/10.3390/molecules29133016), 1 | Compounds 4–6, numerical maxima only, excluding shoulders |
| L07 | [10.1039/D5RA07359F](https://doi.org/10.1039/D5RA07359F), 1 | Compounds 1–3 and control 4, missing peaks omitted |
| L08 | [10.1021/acsaom.4c00251](https://doi.org/10.1021/acsaom.4c00251), 2 | Boron complexes 3, 4a, 4d and 4e. Archive both bands of 4e in cyclohexane |
| L09 | [10.1021/acs.joc.5b01958](https://doi.org/10.1021/acs.joc.5b01958), 3 | TPz–Ph. Interpret EA as ethyl acetate and archive unspecified ether |
| L10 | [10.3390/ijms23031315](https://doi.org/10.3390/ijms23031315), 3 | Four anthracene derivatives in 15 solvents |
| L11 | [10.3390/molecules24132434](https://doi.org/10.3390/molecules24132434), 2 | Three ICAN isomers. Retain the [original DOI for 1,5-ICAN](https://doi.org/10.1016/j.jphotochem.2013.07.007) and group by tabulating paper |
| L12 | [10.3390/bios12100851](https://doi.org/10.3390/bios12100851), 1 | Couoxo-LD |
| L13 | [10.3390/chemosensors11030160](https://doi.org/10.3390/chemosensors11030160), 2 | Metallafluorene 5. Archive both mixtures containing DMSO as a cosolvent |

These entries are numerical transcriptions. Refer to the linked publications
for experimental conditions, attribution and original data terms.

The [Takeda, Data and Monkman collection](spec2epsilon/data/takeda_data_monkman_v1.csv) adds 116 numerical observations in 23 solution-emission series from eight articles. Experimental conditions (where established), source table or figure and row-level review flags accompany the data. A saturated cyclohexane measurement and the four short-wave PSeZ control points remain archived but are excluded from calibration.

| Source | Selected emission data |
| --- | --- |
| [10.1002/chem.202202702](https://doi.org/10.1002/chem.202202702), Table 1 | Compound 1, steady-state hybrid CT (1e-5 M, 400 nm excitation) |
| [10.1002/asia.202001173](https://doi.org/10.1002/asia.202001173), Table 1 | Meta macrocycle m-1 (1e-5 M; saturated cyclohexane exception) |
| [10.1039/c6sc04863c](https://doi.org/10.1039/c6sc04863c), Table 1 | Nonbridged DPA–DBPHZ–DPA 4; compound 3 omitted because its band may switch character |
| [10.1002/chem.202101654](https://doi.org/10.1002/chem.202101654), Table 1 | IDB–DBPHZ–IDB and ISB–DBPHZ–ISB, dilute solution |
| [10.1039/D1TC05730H](https://doi.org/10.1039/D1TC05730H), Figure 3 printed labels | SiAz 3,11 and SiPh2 2,12 isomers, with source excitation wavelengths |
| [10.1039/D1TC02635F](https://doi.org/10.1039/D1TC02635F), Table 1 | PSeZ–DBPHZ–PSeZ ax–ax short-wave band (LE/weak CT control); separate 644 nm CT emission in toluene and total PLQY kept in metadata |
| [10.1021/acs.jpcc.9b01458](https://doi.org/10.1021/acs.jpcc.9b01458), Table 1 | Five carbazole–dicyanobenzene derivatives; use printed peak energies in eV, not onsets or converted wavelengths; missing MeCN for 4CzTPN-tBu8 omitted |
| [10.1039/D6TC00518G](https://doi.org/10.1039/D6TC00518G), Table 5 | 0A–J dilute phenanthroimidazoles; first-listed peak used for the authors' Stokes-shift convention; alternative vibronic peaks and total ambient PLQYs kept as metadata |

The LE and hybrid LE/CT phenanthroimidazole series provide negative/control evidence for the reliability assessment; inclusion does not imply suitability for dielectric inversion. These entries are numerical transcriptions, not reproduced figures or article text. Their original experimental data terms and attribution remain with the linked publications.

### Solvent references

The offline lookup uses Winget et al., [Minnesota Solvent Descriptor Database](https://comp.chem.umn.edu/solvation/mnsddb.pdf)
(6 January 2026 revision), columns ε and n (nominal 298 and 293 K respectively,
D line for n). Consult its footnotes for individual temperature exceptions and
the DMSO correction. The compilation provides a URL rather than a DOI.
For triacetin use ε = 7.2 at 20 °C from Dean’s Handbook of Organic Chemistry,
2nd ed., Table 4.10, and the project value 1.430 within the
[reported nD20 range 1.429–1.432](https://www.sigmaaldrich.com/US/en/product/sial/74103).
For 1,2-propanediol use [ε = 32.0](https://doi.org/10.3390/membranes12121236)
with ε temperature unspecified here and [n = 1.432 at 20 °C](https://www.merckmillipore.com/deepweb/assets/sigmaaldrich/product/documents/613/186/p1009pis.pdf).
For 2-methyltetrahydrofuran use ε = 6.97 at 25 °C from the [solvent selection guide](https://www.sigmaaldrich.com/deepweb/assets/sigmaaldrich/product/documents/115/677/greener_solvent_alternatives.pdf#page=4) and a representative n = 1.406 within the 1.4046–1.4066 range at 20 °C from the [product data sheet](https://www.furan.com/assets/uploads/2022/08/Product-data-sheet-2-Methyltetrahydrofuran-1.pdf#page=3).
Hexane and dioxane refer to n-hexane and 1,4-dioxane. These defaults do
not establish the experimental conditions of the peak measurements.
Prefer measured constants for other temperatures or compositions.

### Adding published data

Add a new UTF-8 file matching spec2epsilon/data/*_v*.csv with the same header
as dtu_v1.csv. Assign globally unique series IDs per source, probe and band.
Include citation, license, experimental conditions and transformations here.
Use a DOI in source, nm or eV in unit, and a single peak per series and solvent.
Check for overlap with earlier collections. Keep only one active version of
each collection. Classify new solvents in the protic column. Register aliases and constants in solvents.csv,
document the source and version any change to existing working values.
Run `python -m unittest discover -s tests` and inspect the atlas before release.

### Additional film evidence (Takeda, Data and Monkman)

[Film peak collection](spec2epsilon/data/takeda_data_monkman_films_v1.csv)
adds 43 film measurements linked to 17 existing solution series via
`film_metadata.csv`. The static dielectric constant is blank on every film
row. The existing Zeonex and CBP assumption of nᵣ = 1.55 is retained where
a default estimate is appropriate; this is not a measured sample index.
DPEPO and TCTA require a supplied index in original mode. Approximate peaks read from plots
are explicitly marked with their reading resolution; the uncertainty
is metadata, not an extra uncertainty model in the film inversion.

- [Izumi et al.](https://doi.org/10.1002/asia.202001173), Fig. 6:
  m-1 prompt fluorescence in Zeonex and CBP.
- [Izumi et al.](https://doi.org/10.1002/chem.202101654), Fig. 5:
  dominant steady-state film emission of IDB/ISB. LE and CT contributions
  are distinct, so the peaks are not interpreted as a pure CT shift.
- [SiAz](https://doi.org/10.1021/acsami.0c17295), Fig. 3:
  prompt/assigned singlet emission, not the longer-wavelength RTP band.
  [Hosono et al.](https://doi.org/10.1039/D1TC05730H), Table 1:
  corresponding 2,12-isomer film maxima in three hosts.
- [Goto et al.](https://doi.org/10.1039/D1TC02635F), Fig. 5:
  short-wave LE emission of PSeZ as a diagnostic control, without a valid
  solution fit.
- [Etherington et al.](https://doi.org/10.1021/acs.jpcc.9b01458), Fig. 3
  and Table 2: loading series of 4CzIPN in Zeonex and neat pristine/annealed
  films. The 3–10 wt% aggregate-sensitive and neat samples are retained as
  diagnostic evidence, not used as host dielectric estimates.
- [Krawiec et al.](https://doi.org/10.1039/D6TC00518G), Fig. 6 and
  Table 6: ten Zeonex PL maxima. The ten CBP wavelengths are recorded
  as reported values from the combined photoluminescence/device table;
  because independent PL versus EL peak assignment is not explicit, they
  are diagnostic-only pending verification against the PL spectra. No
  CBP PLQY is assigned to 0I because the table and figure disagree.

### Film eligibility audit

All 43 observations remain available. Of these, 28 are diagnostic only.
In addition to the ten ambiguous CBP wavelengths and five aggregated or neat
4CzIPN samples, this covers the following measurements.

- Four IDB/ISB maxima in Zeonex and CBP (Fig. 5). The Zeonex peak is mainly
  locally excited (LE). The CBP tail does not isolate a CT maximum.
- Two PSeZ short-wave controls and the six Zeonex LE controls 0A–0D, 0F
  and 0H. The latter remain in the solution benchmark.
- SiPh2 in TCTA. Table 1 gives a phosphorescence lifetime and the PL
  maximum is not assigned separately to fluorescence.

For SiPh2 (4) in DMF the [author manuscript](https://ir.library.osaka-u.ac.jp/repo/ouka/all/98089/JMaterChemC_10_12_4905.pdf#page=4)
gives 601 nm and 13% in both Fig. 3b and the text. The
[published text](https://doi.org/10.1039/D1TC05730H) gives 615 nm and 6%.
We retain the internally consistent figure series and flag this discrepancy.
The film loadings are from [Figs. 4–5 of the preprint](https://chemrxiv.org/engage/chemrxiv/article-details/61a1945b8029916039f43c08).

Diagnostic-only rows carry an `exclude_reason` and appear in Film atlas
without inversion or a contribution to weighted estimates, even if a common
index is supplied. The 715 solution calibration points and 99 fitted
series are unchanged. No onset or device-only peak is substituted for
an independently assigned fluorescence maximum.
