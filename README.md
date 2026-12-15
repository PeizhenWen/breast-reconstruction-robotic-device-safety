# Safety Reporting and Cross-Border Recall Timing for Breast Reconstruction and Robotic Devices

Code and aggregate summary outputs for the analyses and figures reported in the study above. All source data are obtained from public repositories.

## Contents

### `code/`
- `code/stage1_analyze_all.py`
- `code/stage1_fetch_data.py`
- `code/stage2_make_figures.py`
- `code/tnr_nogrid_mpl.py`

### `results/`
- `results/adjudication_breast_devices.csv`
- `results/master_results.json`
- `results/tri_national_recall_lag.csv`

### `environment/`
- `environment/raw_data_sha256.json`
- `environment/python_requirements.lock`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python and/or R dependencies listed in `environment/`.
2. Retrieve the public source datasets using the acquisition scripts in `code/`.
3. Execute the analytical and statistical scripts in `code/` to regenerate `results/master_results.json` and derived summary tables.
4. Run the figure-generation script(s) in `code/` to reproduce the publication figures in `figures/`.
