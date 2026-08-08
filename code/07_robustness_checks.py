from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
from scipy.stats import chi2
from statsmodels.stats.outliers_influence import variance_inflation_factor

from common import (
    ADOPTION_FORMULAS,
    PRODUCTIVITY_FORMULAS,
    ensure_output_dirs,
    fit_logit,
    load_analysis_data,
    odds_ratio_frame,
)


def likelihood_ratio_test(reduced, full) -> tuple[float, int, float]:
    stat = float(2 * (full.llf - reduced.llf))
    df = int(len(full.params) - len(reduced.params))
    p = float(chi2.sf(stat, df))
    return stat, df, p


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    out = np.empty(n)
    out[order] = adjusted
    return out.tolist()


def joint_wald_new_terms(base, extended) -> tuple[float, int, float, list[str]]:
    base_terms = set(base.params.index)
    new_terms = [t for t in extended.params.index if t not in base_terms]
    if not new_terms:
        raise ValueError("No new interaction terms detected.")
    names = list(extended.params.index)
    R = np.zeros((len(new_terms), len(names)))
    for i, term in enumerate(new_terms):
        R[i, names.index(term)] = 1
    test = extended.wald_test(R, scalar=True)
    return float(test.statistic), len(new_terms), float(test.pvalue), new_terms


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce focal robustness checks.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()

    root = Path(args.root)
    dirs = ensure_output_dirs(root)
    df = load_analysis_data(args.data)

    linear = fit_logit(ADOPTION_FORMULAS["Model 3"], df)
    spline_formula = ADOPTION_FORMULAS["Model 3"].replace(
        "age_z_model",
        "bs(age_z_model, df=4, degree=3, include_intercept=False)",
    )
    spline = fit_logit(spline_formula, df)
    lr, lr_df, lr_p = likelihood_ratio_test(linear, spline)
    spline_out = pd.DataFrame([
        {
            "specification": "Model 3 linear age",
            "log_likelihood": float(linear.llf),
            "AIC": float(linear.aic),
            "BIC": float(linear.bic),
            "parameters": int(len(linear.params)),
            "LR_chi2_vs_linear": np.nan,
            "LR_df": np.nan,
            "LR_p": np.nan,
        },
        {
            "specification": "Model 3 cubic age spline (df=4)",
            "log_likelihood": float(spline.llf),
            "AIC": float(spline.aic),
            "BIC": float(spline.bic),
            "parameters": int(len(spline.params)),
            "LR_chi2_vs_linear": lr,
            "LR_df": lr_df,
            "LR_p": lr_p,
        },
    ])
    spline_out.to_csv(dirs["diagnostics"] / "age_spline_model_comparison.csv", index=False)

    interaction_specs = {
        "Gender x productive-educational repertoire": "C(gender, Treatment(reference=2)):productive_educational_repertoire_z_model",
        "Age x productive-educational repertoire": "age_z_model:productive_educational_repertoire_z_model",
        "Socioeconomic position x productive-educational repertoire": "C(ses_amai, Treatment(reference=4)):productive_educational_repertoire_z_model",
        "Gender x socioeconomic position": "C(gender, Treatment(reference=2)):C(ses_amai, Treatment(reference=4))",
        "Age x socioeconomic position": "age_z_model:C(ses_amai, Treatment(reference=4))",
    }
    interaction_rows = []
    for label, term in interaction_specs.items():
        extended = fit_logit(ADOPTION_FORMULAS["Model 3"] + " + " + term, df)
        wald, wdf, wp, terms = joint_wald_new_terms(linear, extended)
        lr_stat, ldf, lp = likelihood_ratio_test(linear, extended)
        interaction_rows.append({
            "interaction": label,
            "number_of_interaction_terms": len(terms),
            "Wald_chi2": wald,
            "Wald_df": wdf,
            "Wald_p": wp,
            "LR_chi2": lr_stat,
            "LR_df": ldf,
            "LR_p": lp,
            "AIC": float(extended.aic),
            "BIC": float(extended.bic),
        })
    interaction_table = pd.DataFrame(interaction_rows)
    interaction_table["Wald_p_BH"] = benjamini_hochberg(interaction_table["Wald_p"].tolist())
    interaction_table.to_csv(dirs["diagnostics"] / "exploratory_interactions.csv", index=False)

    # VIF for the Model 3 design matrix, excluding the intercept.
    _, X = patsy.dmatrices(ADOPTION_FORMULAS["Model 3"], df, return_type="dataframe")
    vif_rows = []
    for i, col in enumerate(X.columns):
        if col == "Intercept":
            continue
        vif_rows.append({"term": col, "VIF": float(variance_inflation_factor(X.to_numpy(float), i))})
    pd.DataFrame(vif_rows).to_csv(dirs["diagnostics"] / "model3_vif.csv", index=False)

    # Sensitivity to respondents who selected only the residual 'other' technology category.
    users = df.loc[df["declared_ai_user"].eq(1)].copy()
    users["comfort_5cat_user"] = users["comfort_5cat_user"].astype(int)
    original = fit_logit(PRODUCTIVITY_FORMULAS["Model 2"], users)
    sensitivity_users = users.loc[users["p19_other_only_user"].eq(0)].copy()
    sensitivity = fit_logit(PRODUCTIVITY_FORMULAS["Model 2"], sensitivity_users)

    focal_terms = [
        "productive_educational_repertoire_z_model",
        "transactional_repertoire_z_model",
        "informational_repertoire_z_model",
        "social_communication_repertoire_z_model",
        "entertainment_repertoire_z_model",
        "C(comfort_5cat_user, Treatment(reference=3))[T.4]",
        "C(comfort_5cat_user, Treatment(reference=3))[T.5]",
        "ai_technology_diversity_z_model",
    ]
    rows = []
    for label, result in [("Original Model 2 (N=600)", original), ("Excluding other-only (N=592)", sensitivity)]:
        frame = odds_ratio_frame(result).set_index("term")
        for term in focal_terms:
            row = frame.loc[term]
            rows.append({
                "specification": label,
                "term": term,
                "predictor": row["predictor"],
                "OR": row["OR"],
                "CI_low": row["CI_low"],
                "CI_high": row["CI_high"],
                "p_value": row["p_value"],
            })
    sensitivity_table = pd.DataFrame(rows)
    sensitivity_table.to_csv(dirs["tables"] / "other_only_sensitivity_productivity_model2.csv", index=False)

    print("Age spline comparison")
    print(spline_out.to_string(index=False))
    print("\nOther-only sensitivity")
    print(sensitivity_table.loc[sensitivity_table["term"].isin([
        "ai_technology_diversity_z_model",
        "C(comfort_5cat_user, Treatment(reference=3))[T.4]",
        "C(comfort_5cat_user, Treatment(reference=3))[T.5]",
        "social_communication_repertoire_z_model",
    ])].to_string(index=False))


if __name__ == "__main__":
    main()
