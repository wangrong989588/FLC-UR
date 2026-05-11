# Fault-aware Local Correction (FLC) for Stratigraphic Surface Modeling

This repository contains the Python workflow and reproducibility materials for a fault-aware local correction framework for stratigraphic surface modeling in fault-controlled engineering geological settings.

The workflow uses a baseline interpolated surface and applies a spatially constrained correction within a fault-affected zone. It is designed for cases where predictions near faults need improvement while stable non-faulted areas should remain unchanged.

## Repository Structure

```text
FLC_GitHub_Code_Package_20260511/
├─ src/
│  ├─ core/              # Core FLC, UR/UR+, and synthetic workflow scripts
│  ├─ analysis/          # Validation, profile, and spatial error analysis scripts
│  ├─ figures/           # Manuscript figure and ablation/sensitivity scripts
│  └─ utils/             # Reserved for reusable helper modules
├─ examples/
│  └─ synthetic/         # Synthetic experiment inputs and summary tables
├─ outputs_reference/    # Reference tables and figures used for manuscript checks
├─ docs/                 # Workflow notes and upload checklist
├─ requirements.txt
├─ .gitignore
└─ README.md
```

## Main Components

- `src/core/S1.py` and `src/core/S2.py`: controlled synthetic scenarios.
- `src/core/synthetic_A_runner.py`: additional synthetic benchmark workflow.
- `src/legacy_real_case/`: original raster-based real-case workflow scripts retained for traceability. These scripts still need local-path cleanup before public execution.
- `src/figures/real_flc_ablation_points.py`: point-based real-case ablation implementation.
- `src/analysis/analyze_validation.py`: independent validation metrics and plots.
- `src/analysis/analyze_error_spatial.py`: spatial residual analysis along faults.
- `src/figures/flc_fault_attribute_sensitivity.py`: sensitivity analysis for fault displacement and correction-zone width.
- `src/figures/flc_regularization_diagnostics.py`: diagnostics for the distance-decay regularization effect.

## Data Availability

The public package includes synthetic experiment data and derived summary outputs.

The original Banji Coal Mine geological and borehole data are not included because they may be proprietary or require permission from the data provider. Users can run the workflow on their own datasets by preparing the required tables and rasters described in `docs/ORIGINAL_WORKFLOW_README.md`.

## Requirements

Python 3.10+ is recommended. The workflow was developed mainly with Python 3.12.

Install dependencies with:

```bash
pip install -r requirements.txt
```

Some geospatial dependencies, especially `rasterio`, `geopandas`, and `fiona`, may be easier to install through conda:

```bash
conda create -n flc python=3.12
conda activate flc
conda install -c conda-forge numpy pandas matplotlib scipy geopandas shapely rasterio fiona pykrige scikit-learn openpyxl xlrd
```

## Notes Before Public Release

Several real-case and manuscript-figure scripts were developed during manuscript preparation and may still contain local absolute paths. Before running on another machine, update path variables near the top of each script or refactor them into a shared configuration file.

Do not add raw mine data, ArcGIS projects, manuscript Word files, or temporary result folders to the public repository unless permissions are confirmed.
