# Data attribution

Mudassir Ali Sayyed, Tom Seifert, Stephan Zieger, Simeon Schwarzenberg, Aditya Deshmukh, Micha Haase and Jan Langer (2025). *A Multi-Model Dataset for BOSCH Plasma-Etching: Optical Emission Spectra, Process Parameters, and Wafer Measurements for Data-Driven Plasma Modeling*. Version 1. Zenodo. [DOI 10.5281/zenodo.17122442](https://doi.org/10.5281/zenodo.17122442).

The source data are licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Experiments were conducted at the Center for Microtechnologies in Chemnitz, Germany. The original researchers supplied the experimental data. They do not endorse this independent analysis.

The three files in `data/raw` are unchanged copies. Their MD5 values match the [published file list](https://zenodo.org/records/17122442).

| File | Published MD5 |
|---|---|
| Process_data.nc | 4567d24ec2125102a2e5129203ba31fa |
| Dictionary_process.nc | 0dde5a3a913eb1fa8512ef2f8748fb34 |
| Si_Oxide_etch_89_points.csv | 446e75b040eea37b634eeb8f763a62fc |

Changes in PlasmaIQ include decoding, filtering, aggregation, alignment by wafer ID, derived RF and spatial features, predictions, statistical screens and visualizations. Data adaptations retain attribution under CC BY 4.0. The accompanying code has no separate open-source license assigned. The source record includes separate spectroscopy files. This release uses only process signals and wafer metrology.
