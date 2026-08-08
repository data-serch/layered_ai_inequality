# Manuscript-to-code map

| Manuscript item | Script | Generated file |
|---|---|---|
| Analytical-variable construction | `code/01_data_preparation.py` | `outputs/diagnostics/data_validation.json` |
| Table 1 | `code/02_descriptive_results.py` | `outputs/tables/table1_digital_repertoire_composition.csv` |
| Table 2 | `code/02_descriptive_results.py` | `outputs/tables/table2_descriptive_characteristics.csv` |
| Table 3 | `code/03_declared_adoption.py` | `outputs/tables/table3_declared_adoption_full.csv`; `table3_model_fit.csv` |
| Figure 1 | `code/03_declared_adoption.py` | `outputs/figures/figure1_adjusted_probabilities.png/.svg`; supporting CSV |
| Figure 2 | `code/03_declared_adoption.py` | `outputs/figures/figure2_average_marginal_effects.png/.svg`; supporting CSV |
| Multinomial uncertainty analysis | `code/04_uncertainty_multinomial.py` | `multinomial_rrrs.csv`; `multinomial_direct_equation_contrasts.csv` |
| Uncertainty leave-one-out check | `code/04_uncertainty_multinomial.py` | `outputs/diagnostics/uncertainty_pacific_leave_one_out*.csv` |
| Table 4 | `code/05_khb.py` | `outputs/tables/table4_khb_decomposition.csv` |
| KHB joint SES tests | `code/05_khb.py` | `outputs/diagnostics/khb_joint_ses_tests.csv` |
| Table 5 | `code/06_user_evaluations.py` | `outputs/tables/table5_user_evaluations_full.csv`; `table5_model_fit.csv` |
| Figure 3 | `code/06_user_evaluations.py` | `outputs/figures/figure3_productivity_by_comfort.png/.svg`; supporting CSV |
| Age spline | `code/07_robustness_checks.py` | `outputs/diagnostics/age_spline_model_comparison.csv` |
| Exploratory interactions + BH adjustment | `code/07_robustness_checks.py` | `outputs/diagnostics/exploratory_interactions.csv` |
| VIF | `code/07_robustness_checks.py` | `outputs/diagnostics/model3_vif.csv` |
| Other-only sensitivity | `code/07_robustness_checks.py` | `outputs/tables/other_only_sensitivity_productivity_model2.csv` |
| Automated numerical checks | `code/08_validate_replication.py` | `outputs/diagnostics/replication_validation.csv` |
