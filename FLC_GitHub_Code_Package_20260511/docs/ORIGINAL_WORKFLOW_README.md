# Fault-aware Locally Corrected (FLC) Workflow for Stratigraphic Surface Modeling

## Overview

This repository contains a reproducible Python workflow for stratigraphic surface modeling under fault constraints. The workflow was developed for the roof surface of the Taiyuan Formation in the Banji Coal Mine and implements the full modeling chain of the proposed Fault-aware Locally Corrected method, including:

- baseline surface interpolation by universal kriging
- fault geometry discretization and along-strike parameterization
- construction of a multi-fault displacement field and fault influence zone mask
- calibration of the local correction intensity parameter
- independent UR and UR+ comparison workflow
- synthetic experiments for controlled comparison
- validation-point accuracy analysis
- spatial error analysis
- profile plotting

The workflow is intended for geological surface modeling in faulted mining areas where local improvement near faults is required while maintaining stability outside the fault influence zone.

---

## Workflow structure

The workflow consists of the following major steps:

### 1. Baseline interpolation
A continuous reference structural surface `Z1` is generated from borehole data using universal kriging.

### 2. StepA: fault geometry discretization and along-strike parameterization
Fault centerlines and along-strike point data are processed to generate:

- per-fault sided point tables
- along-strike sampled fault attributes
- asymmetric influence radii on the hanging wall and footwall

### 3. StepB: multi-fault displacement field construction
The along-strike outputs from StepA are used to construct:

- `Uz.tif` for vertical displacement
- `band_mask.tif` for the fault influence zone
- per-fault calibration statistics

This step uses `updown` points to calibrate which side of the fault corresponds to the hanging wall and uses end-cap treatment to avoid artificial extension-line effects near fault tips.

### 4. StepC: beta calibration
The local correction intensity parameter `beta` is searched over a predefined range. For each candidate value, a corrected surface is generated and evaluated at validation points. The best-performing result is saved as the final corrected raster.

### 5. Independent UR and UR+ pipeline
A separate workflow is provided for geometric reconstruction-based comparison:

- unfold training points into continuous space
- interpolate the unfolded surface
- refold to the original domain to obtain `Z_UR`
- feather `Z_UR` to `Z1` near the fault influence zone boundary to obtain `Z_URplus`

### 6. Synthetic experiments
Two synthetic scenarios are implemented:

- `S1`: hard truncation
- `S2`: continuous decay

These experiments are used to compare Z1, FLC, UR, and UR+ under controlled structural assumptions.

### 7. Validation and visualization
Additional scripts are provided for:

- validation-point statistical comparison
- spatial error analysis along the fault
- profile plotting for representative cross sections

---

## Repository contents

### Core modeling scripts

#### `uk.py`
Generates the baseline reference surface by universal kriging from training data.

**Main output**
- `Z1.tif`

#### `stepA_multi_v2.py`
Processes fault centerlines and along-strike points, computes projected distance along fault strike, interpolates fault attributes, and estimates asymmetric radii `R_up` and `R_dn`.

**Main outputs**
- `<fault_id>_points_sided.csv`
- `<fault_id>_alongstrike.csv`
- `all_faultsindex.csv`

#### `StepB_fix_align_calibrated.py`
Builds the multi-fault vertical displacement field and fault influence zone mask. This script uses `updown` points to calibrate fault-side consistency and outputs per-fault quality statistics.

**Main outputs**
- `Uz.tif`
- `Ux.tif`
- `Uy.tif`
- `band_mask.tif`
- `per_fault_stats.csv`

#### `stepC_beta_fine.py`
Searches for the optimal `beta` value and generates the best corrected surface.

**Main outputs**
- `beta_sweep.csv`
- `Z_final_betaBest.tif`
- `validation_compare_betaBest.csv`
- `metrics.txt`

#### `UR.PY`
Implements the full independent UR to UR+ workflow, including unfolding, interpolation in unfolded space, refolding, boundary feathering, and validation.

**Main outputs**
- `ZU_unfolded.tif`
- `Z_UR.tif`
- `band_feather_weight.tif`
- `Z_URplus.tif`
- `valid_eval_UR_URplus.csv`
- `metrics_UR_URplus.json`

---

### Analysis and figure scripts

#### `synthetic.py`
Runs synthetic experiments for S1 and S2, evaluates Z1, FLC, UR, and UR+, and exports maps, profiles, and metrics.

**Main outputs**
- `synthetic_metrics_UK.csv`
- `synthetic_best_lambda_beta.csv`
- scenario-specific maps and profile files

#### `analyze_validation.py`
Compares Z1, FLC, and UR+ against validation-point true values and computes statistical metrics such as RMSE, MAE, bias, and R².

**Main outputs**
- `validation_comparison.png`
- `error_box_plot_comparison.png`
- `error_distribution_comparison.png`
- `detailed_results.xlsx`
- `summary_statistics.xlsx`
- `comparison_summary.md`

#### `analyze_error_spatial.py`
Analyzes the spatial distribution of FLC errors relative to fault position, especially fault tips versus mid-segments, and generates maps and summary reports.

**Main outputs**
- `error_spatial_distribution.png`
- `error_by_fault_zone.png`
- `error_spatial_attributes.csv`
- `error_by_fault_zone.csv`
- `error_spatial_report.md`

#### `plot_profiles_xz.py`
Plots six representative profiles for visual comparison of `Z1`, `Z_FLC`, and the fault influence band.

**Main output**
- `profiles_all_2rows.png`

---

## Data requirements

The workflow assumes the following input data are available:

### Raster data
- baseline surface raster or interpolation grid
- reference raster for georeferencing
- StepB outputs such as `Uz.tif` and `band_mask.tif`

### Vector and table data
- fault centerline shapefile
- along-strike fault point shapefile
- training borehole points with `X`, `Y`, and `Z`
- validation points with `X`, `Y`, and `Z`
- sided fault points containing `updown`

### Required fields in point or table data
Depending on the script, the following fields may be required:

- `X`
- `Y`
- `Z`
- `disp`
- `dip`
- `dipdir`
- `SR`
- `updown`

---

## Software requirements

- Python 3.12

Required packages:

- NumPy
- Pandas
- Matplotlib
- SciPy
- GeoPandas
- Shapely
- Rasterio
- PyKrige

Some scripts also use:

- scikit-learn
- openpyxl
- xlrd
- fiona

Example installation:

```bash
pip install numpy pandas matplotlib scipy geopandas shapely rasterio pykrige scikit-learn openpyxl xlrd fiona