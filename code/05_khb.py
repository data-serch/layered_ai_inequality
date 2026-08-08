from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy.stats import chi2, norm

from common import ADOPTION_FORMULAS, SEED, ensure_output_dirs, load_analysis_data

FOCAL = {
    "Women": "C(gender, Treatment(reference=2))[T.1]",
    "Age, 1-SD increase": "age_z_model",
    "A/B": "C(ses_amai, Treatment(reference=4))[T.1]",
    "C+": "C(ses_amai, Treatment(reference=4))[T.2]",
    "C/C-": "C(ses_amai, Treatment(reference=4))[T.3]",
}
SES_GAPS = ["A/B", "C+", "C/C-"]


def fit_logit_matrix(y: np.ndarray, X: np.ndarray):
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise np.linalg.LinAlgError("Design matrix is not full rank.")
    for method, maxiter in [("newton", 200), ("lbfgs", 500)]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = sm.Logit(y, X).fit(method=method, maxiter=maxiter, disp=False, warn_convergence=False)
            if res.mle_retvals.get("converged", False) and np.isfinite(res.params).all():
                return res
        except Exception:
            pass
    raise RuntimeError("Logit fit failed.")


def classify(total: float, direct: float, component: float) -> str:
    if np.sign(total) == np.sign(direct) and np.sign(component) == np.sign(total) and abs(direct) < abs(total):
        return "Attenuation"
    if np.sign(total) == np.sign(direct) and np.sign(component) != np.sign(total) and abs(direct) > abs(total):
        return "Suppression"
    return "Mixed or indeterminate"


def estimate_spec(y, Xr, Xf, M, reduced_cols, full_cols, label):
    pi = np.linalg.lstsq(Xr, M, rcond=None)[0]
    R = M - Xr @ pi
    Xa = np.column_stack([Xr, R])
    full = fit_logit_matrix(y, Xf)
    aux = fit_logit_matrix(y, Xa)
    records = []
    for gap, term in FOCAL.items():
        jr = reduced_cols.index(term)
        jf = full_cols.index(term)
        total = float(aux.params[jr])
        direct = float(full.params[jf])
        component = total - direct
        share = np.nan if np.isclose(total, 0) else 100 * component / total
        records.append({
            "Digital specification": label,
            "Gap": gap,
            "KHB total b": total,
            "Direct b": direct,
            "Decomposed component b": component,
            "Share (%)": share,
            "Pattern": classify(total, direct, component),
        })
    return records


def build_matrices(df: pd.DataFrame):
    y1, Xr_df = patsy.dmatrices(ADOPTION_FORMULAS["Model 1"], df, return_type="dataframe")
    _, Xd_df = patsy.dmatrices(ADOPTION_FORMULAS["Model 2"], df, return_type="dataframe")
    _, Xp_df = patsy.dmatrices(ADOPTION_FORMULAS["Model 3"], df, return_type="dataframe")
    y = np.asarray(y1).ravel().astype(float)
    Xr = np.asarray(Xr_df, dtype=float)
    Xd = np.asarray(Xd_df, dtype=float)
    Xp = np.asarray(Xp_df, dtype=float)
    Md = df[["overall_diversity_z_model"]].to_numpy(dtype=float)
    Mp = df[[
        "productive_educational_repertoire_z_model",
        "transactional_repertoire_z_model",
        "informational_repertoire_z_model",
        "social_communication_repertoire_z_model",
        "entertainment_repertoire_z_model",
    ]].to_numpy(dtype=float)
    return y, Xr, Xd, Xp, Md, Mp, list(Xr_df.columns), list(Xd_df.columns), list(Xp_df.columns)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce KHB decompositions with paired respondent-level bootstrap inference.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    root = Path(args.root)
    dirs = ensure_output_dirs(root)
    df = load_analysis_data(args.data)
    y, Xr, Xd, Xp, Md, Mp, cr, cd, cp = build_matrices(df)

    specs = {
        "Overall digital diversity": (Xd, Md, cd),
        "Five digital repertoires": (Xp, Mp, cp),
    }

    point_records = []
    for label, (Xf, M, cf) in specs.items():
        point_records.extend(estimate_spec(y, Xr, Xf, M, cr, cf, label))
    points = pd.DataFrame(point_records)

    rng = np.random.default_rng(SEED)
    boot_records = []
    valid = 0
    attempts = 0
    max_attempts = max(args.bootstrap + 250, int(args.bootstrap * 1.25))
    n = len(y)

    while valid < args.bootstrap and attempts < max_attempts:
        attempts += 1
        idx = rng.integers(0, n, size=n)
        attempt_records = []
        failed = False
        try:
            for label, (Xf, M, cf) in specs.items():
                attempt_records.extend(
                    estimate_spec(y[idx], Xr[idx], Xf[idx], M[idx], cr, cf, label)
                )
        except Exception:
            failed = True
        if failed:
            continue
        valid += 1
        for rec in attempt_records:
            rec["Valid replication"] = valid
            boot_records.append(rec)

    if valid < args.bootstrap:
        raise RuntimeError(f"Only {valid} valid paired bootstrap replications after {attempts} attempts.")

    boot = pd.DataFrame(boot_records)
    summary_rows = []
    for _, point in points.iterrows():
        group = boot.loc[
            (boot["Digital specification"] == point["Digital specification"])
            & (boot["Gap"] == point["Gap"])
        ]
        row = point.to_dict()
        for col, prefix in [
            ("KHB total b", "Total"),
            ("Direct b", "Direct"),
            ("Decomposed component b", "Decomposed"),
        ]:
            values = group[col].to_numpy(float)
            lo, hi = np.quantile(values, [0.025, 0.975])
            row[f"{prefix} CI low"] = float(lo)
            row[f"{prefix} CI high"] = float(hi)
        comp = group["Decomposed component b"].to_numpy(float)
        se = float(np.std(comp, ddof=1))
        z = float(point["Decomposed component b"] / se)
        row["Bootstrap SE decomposed"] = se
        row["Wald p"] = float(2 * norm.sf(abs(z)))
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(dirs["tables"] / "table4_khb_decomposition.csv", index=False)

    joint_rows = []
    for label in specs:
        ses = summary.loc[(summary["Digital specification"] == label) & summary["Gap"].isin(SES_GAPS)].set_index("Gap").loc[SES_GAPS]
        point_vec = ses["Decomposed component b"].to_numpy(float)
        wide = (
            boot.loc[(boot["Digital specification"] == label) & boot["Gap"].isin(SES_GAPS)]
            .pivot(index="Valid replication", columns="Gap", values="Decomposed component b")
            .loc[:, SES_GAPS]
        )
        cov = np.cov(wide.to_numpy(float), rowvar=False, ddof=1)
        stat = float(point_vec @ np.linalg.inv(cov) @ point_vec)
        p = float(chi2.sf(stat, len(SES_GAPS)))
        joint_rows.append({"Digital specification": label, "Wald chi2": stat, "df": 3, "p_value": p})
    pd.DataFrame(joint_rows).to_csv(dirs["diagnostics"] / "khb_joint_ses_tests.csv", index=False)

    pd.DataFrame([{
        "target_valid_replications": args.bootstrap,
        "valid_replications": valid,
        "attempts": attempts,
        "seed": SEED,
    }]).to_csv(dirs["diagnostics"] / "khb_bootstrap_run.csv", index=False)

    print(summary[["Digital specification", "Gap", "KHB total b", "Direct b", "Decomposed component b", "Share (%)", "Decomposed CI low", "Decomposed CI high", "Wald p"]].to_string(index=False))


if __name__ == "__main__":
    main()
