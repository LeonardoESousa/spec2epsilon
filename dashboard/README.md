# Browser dashboard

Open [index.html](../docs/index.html) locally or serve it over HTTPS. No Streamlit installation is needed. The phone interface supports a single emission series with solvent names and peaks, using reference constants. Use the existing package for multi-probe CSVs, custom constants or inverse film ε estimates.

## GitHub Pages

In Settings → Pages, select Deploy from a branch, solvent-atlas and /docs, then Save. Only the generated HTML is required. Check the URL displayed in Settings. Peak fitting runs in JavaScript on the device. Python builds the published benchmarks and recommendations ahead of time.

After adding data under spec2epsilon/data, classify each new reference solvent in the protic column. From the repository root run

```sh
python -m pip install -r dashboard/requirements.txt
python -m dashboard.build
python -m unittest discover -s tests
```

Commit docs/index.html with the data updates. Pages will serve the revised snapshot after deployment.

## Python service

Connect the GitHub branch to a Render Web Service. Use the repository root and Python 3.12. Build with `pip install -r dashboard/requirements.txt` and start with `uvicorn dashboard.server:app --host 0.0.0.0 --port $PORT`. For local use run `python -m uvicorn dashboard.server:app` and visit http://127.0.0.1:8000/. The service serves the same interface, rebuilds the reference results at startup and computes user fits using the package benchmark. It sends selected solvent names and energies to POST /fit. The application does not save submitted data or add them to the atlas. Use the standalone file for private measurements.

## Evidence

An exclusion is evaluated on the same other solvents with and without the candidate in training. Each fold requires three remaining training solvents. Predicting a candidate poorly does not establish that it hurts predictions elsewhere. Series MAE reductions are aggregated by median within each source group and then across groups. The exploratory rule suggests testing omission with at least five groups, positive gains in at least 80% and a median gain of at least 5 meV. It never silently removes data. Multiple series can be correlated and the collection is selected. This screen is not independent validation or a test of inverse dielectric inference.
