# Local Path Refactor Notes

Some manuscript-preparation scripts were copied from the working research folder and still contain local paths such as `E:/Interpolation/...`.

This is expected for the current archive, but these scripts should be refactored before a polished public release:

- `src/analysis/analyze_validation.py`
- `src/analysis/analyze_error_spatial.py`
- `src/analysis/plot_profiles_xz.py`
- `src/analysis/plot_rmse_lambda_beta.py`
- `src/legacy_real_case/run_FLC_A_infer_W.py`
- `src/legacy_real_case/lambda_beta_sweep_runner.py`
- `src/legacy_real_case/UR_local_refine.py`
- `src/legacy_real_case/make_side_mask_calibrated.py`
- `src/figures/real_flc_ablation_points.py`
- `src/figures/flc_fault_attribute_sensitivity.py`
- `src/figures/flc_regularization_diagnostics.py`
- `src/figures/make_complete_figure15_table4.py`
- `src/figures/make_figure4_lambda_beta_from_upper_data.py`
- `src/figures/make_sensitivity_2x2.py`
- `src/figures/plot_validation_figure5.py`
- `src/figures/plot_ablation_publication_v2.py`
- `src/figures/plot_ablation_metrics_bar.py`
- `src/figures/plot_ablation_beta_sweep.py`

Recommended cleanup:

1. Move path variables into `config.yaml`.
2. Add command-line arguments for input and output paths.
3. Keep real-case private data outside the GitHub repository.
4. Use `examples/synthetic/` as the default runnable example.
