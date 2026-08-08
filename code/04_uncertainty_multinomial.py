from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm

from common import ADOPTION_FORMULAS, TERM_LABELS, ensure_output_dirs, load_analysis_data


def fit_mnlogit(formula: str, data: pd.DataFrame):
    model = smf.mnlogit(formula=formula, data=data, missing="raise")
    for method, maxiter in [("newton", 400), ("bfgs", 1500)]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = model.fit(method=method, maxiter=maxiter, disp=False, cov_type="HC1")
            if result.mle_retvals.get("converged", False):
                return result
        except Exception:
            pass
    raise RuntimeError("Multinomial logit did not converge.")


def extract_rrr(result, model_name: str) -> pd.DataFrame:
    ci = result.conf_int()
    rows = []
    outcome_labels = {0: "Declared non-use vs declared use", 1: "Uncertainty vs declared use"}
    ci_outcomes = {0: "1", 1: "2"}
    for col in result.params.columns:
        for term in result.params.index:
            beta = float(result.params.loc[term, col])
            low = float(ci.loc[(ci_outcomes[col], term), "lower"])
            high = float(ci.loc[(ci_outcomes[col], term), "upper"])
            p = float(result.pvalues.loc[term, col])
            rows.append({
                "model": model_name,
                "outcome_contrast": outcome_labels[col],
                "term": term,
                "predictor": TERM_LABELS.get(term, term),
                "RRR": float(np.exp(beta)),
                "CI_low": float(np.exp(low)),
                "CI_high": float(np.exp(high)),
                "p_value": p,
            })
    return pd.DataFrame(rows)


def direct_equation_contrasts(result, model_name: str) -> pd.DataFrame:
    cov = result.cov_params()
    rows = []
    for term in result.params.index:
        beta_nonuse = float(result.params.loc[term, 0])
        beta_uncertain = float(result.params.loc[term, 1])
        diff = beta_uncertain - beta_nonuse
        idx_nonuse = ("1", term)
        idx_uncertain = ("2", term)
        var = (
            float(cov.loc[idx_uncertain, idx_uncertain])
            + float(cov.loc[idx_nonuse, idx_nonuse])
            - 2 * float(cov.loc[idx_uncertain, idx_nonuse])
        )
        se = float(np.sqrt(var))
        z = diff / se
        p = float(2 * norm.sf(abs(z)))
        q = 1.959963984540054
        rows.append({
            "model": model_name,
            "term": term,
            "predictor": TERM_LABELS.get(term, term),
            "ratio_of_RRRs_uncertainty_vs_nonuse": float(np.exp(diff)),
            "CI_low": float(np.exp(diff - q * se)),
            "CI_high": float(np.exp(diff + q * se)),
            "p_value": p,
        })
    return pd.DataFrame(rows)


def pacific_leave_one_out(df: pd.DataFrame, formula: str) -> pd.DataFrame:
    uncertain_ids = df.index[df["ai_use_status"].eq(2)].tolist()
    term = "C(region, Treatment(reference=4))[T.1]"
    rows = []
    for i, idx in enumerate(uncertain_ids, 1):
        sub = df.drop(index=idx)
        result = fit_mnlogit(formula, sub)
        cov = result.cov_params()
        diff = float(result.params.loc[term, 1] - result.params.loc[term, 0])
        key1, key2 = ("1", term), ("2", term)
        var = float(cov.loc[key2, key2] + cov.loc[key1, key1] - 2 * cov.loc[key2, key1])
        se = float(np.sqrt(var))
        p = float(2 * norm.sf(abs(diff / se)))
        rows.append({"omitted_uncertain_case": i, "ratio_of_RRRs": float(np.exp(diff)), "p_value": p})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce multinomial AI-use classification models.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--skip-loo", action="store_true", help="Skip the 83 leave-one-out influence fits.")
    args = parser.parse_args()

    root = Path(args.root)
    dirs = ensure_output_dirs(root)
    df = load_analysis_data(args.data)

    models = {}
    rrr_frames = []
    direct_frames = []
    fit_rows = []
    for name, binary_formula in ADOPTION_FORMULAS.items():
        rhs = binary_formula.split("~", 1)[1]
        formula = f"ai_use_status ~ {rhs}"
        result = fit_mnlogit(formula, df)
        models[name] = result
        rrr_frames.append(extract_rrr(result, name))
        direct_frames.append(direct_equation_contrasts(result, name))
        fit_rows.append({
            "model": name,
            "N": int(result.nobs),
            "parameters": int(result.params.size),
            "log_likelihood": float(result.llf),
            "AIC": float(result.aic),
            "BIC": float(result.bic),
            "McFadden_pseudo_R2": float(result.prsquared),
        })

    pd.concat(rrr_frames, ignore_index=True).to_csv(dirs["tables"] / "multinomial_rrrs.csv", index=False)
    direct = pd.concat(direct_frames, ignore_index=True)
    direct.to_csv(dirs["tables"] / "multinomial_direct_equation_contrasts.csv", index=False)
    pd.DataFrame(fit_rows).to_csv(dirs["tables"] / "multinomial_model_fit.csv", index=False)

    model3_formula = "ai_use_status ~ " + ADOPTION_FORMULAS["Model 3"].split("~", 1)[1]
    if not args.skip_loo:
        loo = pacific_leave_one_out(df, model3_formula)
        loo.to_csv(dirs["diagnostics"] / "uncertainty_pacific_leave_one_out.csv", index=False)
        summary = pd.DataFrame([{
            "replications": len(loo),
            "RRR_min": loo["ratio_of_RRRs"].min(),
            "RRR_max": loo["ratio_of_RRRs"].max(),
            "max_p_value": loo["p_value"].max(),
        }])
        summary.to_csv(dirs["diagnostics"] / "uncertainty_pacific_leave_one_out_summary.csv", index=False)
        print("Leave-one-out summary")
        print(summary.to_string(index=False))

    focal = direct.loc[(direct["model"] == "Model 3") & direct["predictor"].isin([
        "Pacific", "Age, 1-SD increase", "A/B", "C+", "C/C-",
        "Productive-educational repertoire, 1-SD increase",
        "Transactional repertoire, 1-SD increase",
        "Informational repertoire, 1-SD increase",
        "Social and communication repertoire, 1-SD increase",
        "Entertainment repertoire, 1-SD increase",
    ])]
    print(focal[["predictor", "ratio_of_RRRs_uncertainty_vs_nonuse", "CI_low", "CI_high", "p_value"]].to_string(index=False))


if __name__ == "__main__":
    main()
