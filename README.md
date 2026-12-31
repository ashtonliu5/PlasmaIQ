# PlasmaIQ

**Can plasma etch telemetry predict mean silicon etch depth on an unseen lot?**

I evaluated 88 measured wafers across 10 lots from a public Bosch etch experiment. The expanded model achieved **97.68 nm mean absolute error**, compared with 183.33 nm using wafer position alone. Each test lot was held out during fitting and model selection.

![PlasmaIQ overview with held-out predictions and spatial review](docs/overview.png)

## Try the dashboard

Use Python 3.12. The dashboard opens historical results and reads equipment traces from the bundled files. No keys, training job or instrument connection required.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

- **Equipment traces** lets you compare pressure and RF signals across 96 runs, including eight without matched metrology.
- **Virtual metrology**, **Lot analysis** and **Model comparison** show predictions, residuals and the selected configuration per held-out lot.
- **Wafer maps** compares 89 measured locations with a reconstructed profile. Try wafer `2024-08-01_03`.
- **Anomaly review** shows how a spatial screening rule responds to its threshold. Try `2024-08-01_07` at a cutoff of 6.

## What helped?

| Mean-depth approach | MAE (nm) | RMSE (nm) | R² |
|---|---:|---:|---:|
| Wafer position alone | 183.33 | 220.93 | 0.6944 |
| Original nested search | 105.63 | 135.85 | 0.8844 |
| Expanded nested search | 97.68 | 126.94 | 0.8991 |

Ten additional RF features lowered MAE by 7.5% relative to the original search and improved six of ten lots. The expanded search performed worse on edge-to-center difference and depth variation. Results depend on the target.

The map uses the earlier Step 21 mean prediction plus a profile learned from wafer position. Its pointwise MAE was 140.26 nm. Two measurements accounted for 59.57% of squared map error. The spatial screen uses measured depths after processing. Neither site has a confirmed defect label.

## Reproduce the analysis

Run from the repository root in a clean environment. Use the dashboard requirements alone for deployment.

```sh
python -m pip install -r analysis/requirements-analysis.txt
python reproduce.py
```

The runner executes Steps 14–29 from the saved Step 13 feature table and three original data files. It writes to `outputs/`, checks the 15 final MAEs against the dashboard snapshot and leaves that snapshot unchanged. The archived table includes earlier predictions and residuals. Models use explicit feature lists to exclude these and metrology targets. The original Steps 1–13 are outside this release, so the first feature extraction cannot be regenerated from raw files here.

| Stage | Scripts | Purpose |
|---|---|---|
| Validation | 14–20 | Timing ablation, nested Ridge, sensitivity, error screens |
| Benchmarks | 21–23 | Mean-depth and spatial model selection |
| Spatial analysis | 24–26 | Map reconstruction and robust site review |
| RF study | 27–29 | Signal audit, paired comparison and expanded search |

Outer folds evaluate a whole lot. Inner folds choose parameters by equal-lot MAE. The principal search considers Ridge, Elastic Net, partial least squares and Huber regression across feature subsets. Reported MAE weights wafers equally. The same cohort informed multiple development rounds. New lots and independent equipment remain untested. The app displays saved predictions and cannot infer new runs.

## Credits

Project by Ashton Liu. Developed with AI assistance for programming, analysis and documentation. Data from [Sayyed et al. (2025), Zenodo](https://doi.org/10.5281/zenodo.17122442), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [data provenance and modifications](DATA.md).
