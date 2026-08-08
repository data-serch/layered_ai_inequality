from __future__ import annotations

from pathlib import Path
import json
import math
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import build_design_matrices

SEED = 20260711
DATA_SHEET = "datos_limpios_codigos"

P5_COLUMNS = [f"P5_{i}" for i in range(1, 22)]
P19_COLUMNS = [f"P19_{i}" for i in range(1, 7)]

REPERTOIRES = {
    "productive_educational_repertoire": ["P5_1", "P5_6", "P5_8", "P5_10", "P5_16", "P5_19"],
    "transactional_repertoire": ["P5_11", "P5_13", "P5_14", "P5_15", "P5_20", "P5_21"],
    "informational_repertoire": ["P5_7", "P5_12"],
    "social_communication_repertoire": ["P5_2", "P5_3", "P5_17", "P5_18"],
    "entertainment_repertoire": ["P5_4", "P5_5", "P5_9"],
}

REPERTOIRE_Z = [f"{name}_z_model" for name in REPERTOIRES]

BASE_PREDICTORS = """
C(gender, Treatment(reference=2))
+ age_z_model
+ C(ses_amai, Treatment(reference=4))
+ C(region, Treatment(reference=4))
+ C(daily_connection_time, Treatment(reference=1))
"""

ADOPTION_FORMULAS = {
    "Model 1": f"declared_ai_user ~ {BASE_PREDICTORS}",
    "Model 2": f"declared_ai_user ~ {BASE_PREDICTORS} + overall_diversity_z_model",
    "Model 3": f"declared_ai_user ~ {BASE_PREDICTORS} + " + " + ".join(REPERTOIRE_Z),
}

COMFORT_RHS = BASE_PREDICTORS + " + " + " + ".join(REPERTOIRE_Z)
COMFORT_FORMULAS = {
    "High comfort": f"high_ai_comfort ~ {COMFORT_RHS}",
    "Very comfortable": f"very_comfortable ~ {COMFORT_RHS}",
}

PRODUCTIVITY_FORMULAS = {
    "Model 1": f"perceived_productivity_gain ~ {COMFORT_RHS}",
    "Model 2": (
        f"perceived_productivity_gain ~ {COMFORT_RHS} "
        "+ C(comfort_5cat_user, Treatment(reference=3)) "
        "+ ai_technology_diversity_z_model"
    ),
}

TERM_LABELS = {
    "C(gender, Treatment(reference=2))[T.1]": "Women",
    "age_z_model": "Age, 1-SD increase",
    "C(ses_amai, Treatment(reference=4))[T.1]": "A/B",
    "C(ses_amai, Treatment(reference=4))[T.2]": "C+",
    "C(ses_amai, Treatment(reference=4))[T.3]": "C/C-",
    "C(region, Treatment(reference=4))[T.1]": "Pacific",
    "C(region, Treatment(reference=4))[T.2]": "North",
    "C(region, Treatment(reference=4))[T.3]": "Bajío",
    "C(region, Treatment(reference=4))[T.5]": "Mexico City Metropolitan Area",
    "C(region, Treatment(reference=4))[T.6]": "Southeast",
    "C(daily_connection_time, Treatment(reference=1))[T.2]": "3-5 hours",
    "C(daily_connection_time, Treatment(reference=1))[T.3]": "5-7 hours",
    "C(daily_connection_time, Treatment(reference=1))[T.4]": "7-9 hours",
    "C(daily_connection_time, Treatment(reference=1))[T.5]": "More than 9 hours",
    "overall_diversity_z_model": "Overall digital diversity, 1-SD increase",
    "productive_educational_repertoire_z_model": "Productive-educational repertoire, 1-SD increase",
    "transactional_repertoire_z_model": "Transactional repertoire, 1-SD increase",
    "informational_repertoire_z_model": "Informational repertoire, 1-SD increase",
    "social_communication_repertoire_z_model": "Social and communication repertoire, 1-SD increase",
    "entertainment_repertoire_z_model": "Entertainment repertoire, 1-SD increase",
    "C(comfort_5cat_user, Treatment(reference=3))[T.1]": "Not at all comfortable",
    "C(comfort_5cat_user, Treatment(reference=3))[T.2]": "Slightly comfortable",
    "C(comfort_5cat_user, Treatment(reference=3))[T.4]": "Somewhat comfortable",
    "C(comfort_5cat_user, Treatment(reference=3))[T.5]": "Very comfortable",
    "ai_technology_diversity_z_model": "AI-technology-category diversity, 1-SD increase",
    "Intercept": "Intercept",
}

SES_LABELS = {1: "A/B", 2: "C+", 3: "C/C-", 4: "D+/D/E"}
STATUS_LABELS = {0: "Declared AI use", 1: "Declared non-use", 2: "Uncertainty"}
COMFORT_LABELS = {
    1: "Not at all comfortable",
    2: "Slightly comfortable",
    3: "Neutral",
    4: "Somewhat comfortable",
    5: "Very comfortable",
}


def population_z(series: pd.Series, mask: pd.Series | None = None) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").astype(float)
    if mask is None:
        mask = pd.Series(True, index=values.index)
    mask = mask.fillna(False).astype(bool) & values.notna()
    mean = values.loc[mask].mean()
    sd = values.loc[mask].std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        raise ValueError(f"Invalid population standard deviation for {series.name}: {sd}")
    out = pd.Series(np.nan, index=values.index, dtype=float)
    out.loc[mask] = (values.loc[mask] - mean) / sd
    return out


def load_analysis_data(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_excel(path, sheet_name=DATA_SHEET, engine="openpyxl")

    required = [
        "owid", "F1", "F2", "F3", "F4", "P3", "P16", "P18", "P21", "P19_98",
        *P5_COLUMNS, *P19_COLUMNS,
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    for columns in (P5_COLUMNS, P19_COLUMNS + ["P19_98"]):
        for col in columns:
            observed = set(pd.to_numeric(df[col], errors="coerce").dropna().unique())
            unexpected = observed - {0, 1}
            if unexpected:
                raise ValueError(f"Unexpected codes in {col}: {sorted(unexpected)}")

    out = df.copy()
    out["respondent_id"] = out["owid"].astype("string")
    out["gender"] = pd.to_numeric(out["F1"], errors="coerce")
    out["age_years"] = pd.to_numeric(out["F2"], errors="coerce")
    out["ses_amai"] = pd.to_numeric(out["F3"], errors="coerce")
    out["region"] = pd.to_numeric(out["F4"], errors="coerce")
    out["daily_connection_time"] = pd.to_numeric(out["P3"], errors="coerce")

    user = out["P16"].eq(1)
    out["declared_ai_user"] = user.astype(int)
    out["self_reported_ai_adoption"] = out["declared_ai_user"]
    out["ai_use_status"] = out["P16"].map({1: 0, 2: 1, 3: 2}).astype(int)
    out["ai_use_uncertainty"] = out["P16"].eq(3).astype(int)

    out["comfort_5cat_user"] = np.where(user, pd.to_numeric(out["P21"], errors="coerce"), np.nan)
    out["high_ai_comfort"] = np.where(user, out["P21"].isin([4, 5]).astype(int), np.nan)
    out["very_comfortable"] = np.where(user, out["P21"].eq(5).astype(int), np.nan)
    out["productivity_3cat_user"] = np.where(user, pd.to_numeric(out["P18"], errors="coerce"), np.nan)
    out["perceived_productivity_gain"] = np.where(user, out["P18"].eq(1).astype(int), np.nan)

    p5 = out[P5_COLUMNS].apply(pd.to_numeric, errors="raise")
    out["overall_digital_diversity"] = p5.sum(axis=1).astype(int)
    for name, items in REPERTOIRES.items():
        out[name] = p5[items].sum(axis=1).astype(int)

    out["age_z_model"] = population_z(out["age_years"])
    out["overall_diversity_z_model"] = population_z(out["overall_digital_diversity"])
    for name in REPERTOIRES:
        out[f"{name}_z_model"] = population_z(out[name])

    p19 = out[P19_COLUMNS].apply(pd.to_numeric, errors="raise")
    tech_count = p19.sum(axis=1).astype(int)
    out["ai_technology_category_diversity"] = np.where(user, tech_count, np.nan)
    out["ai_technology_diversity_z_model"] = population_z(
        out["ai_technology_category_diversity"], user
    )
    out["p19_other_selected_user"] = np.where(user, pd.to_numeric(out["P19_98"], errors="coerce"), np.nan)
    out["p19_other_only_user"] = (
        user & out["P19_98"].eq(1) & p19.eq(0).all(axis=1)
    ).astype(int)

    validate_analysis_data(out)
    return out


def validate_analysis_data(df: pd.DataFrame) -> None:
    checks = {
        "N": len(df),
        "declared_use": int((df["ai_use_status"] == 0).sum()),
        "declared_non_use": int((df["ai_use_status"] == 1).sum()),
        "uncertainty": int((df["ai_use_status"] == 2).sum()),
        "high_comfort": int(pd.Series(df["high_ai_comfort"]).fillna(0).sum()),
        "very_comfortable": int(pd.Series(df["very_comfortable"]).fillna(0).sum()),
        "productivity_gain": int(pd.Series(df["perceived_productivity_gain"]).fillna(0).sum()),
        "other_selected": int(((df["declared_ai_user"] == 1) & df["P19_98"].eq(1)).sum()),
        "other_only": int(df["p19_other_only_user"].sum()),
    }
    expected = {
        "N": 1200,
        "declared_use": 600,
        "declared_non_use": 517,
        "uncertainty": 83,
        "high_comfort": 477,
        "very_comfortable": 241,
        "productivity_gain": 362,
        "other_selected": 11,
        "other_only": 8,
    }
    mismatch = {k: (checks[k], expected[k]) for k in expected if checks[k] != expected[k]}
    if mismatch:
        raise ValueError(f"Data validation failed: {mismatch}")

    expected_categories = {
        "gender": {1, 2},
        "ses_amai": {1, 2, 3, 4},
        "region": {1, 2, 3, 4, 5, 6},
        "daily_connection_time": {1, 2, 3, 4, 5},
    }
    for var, expected_set in expected_categories.items():
        observed = set(df[var].dropna().unique())
        if observed != expected_set:
            raise ValueError(f"Unexpected categories for {var}: {sorted(observed)}")

    partition = sum(df[name] for name in REPERTOIRES)
    if not np.array_equal(partition.to_numpy(), df["overall_digital_diversity"].to_numpy()):
        raise ValueError("The five repertoire scores do not sum to overall digital diversity.")


def fit_logit(formula: str, data: pd.DataFrame):
    result = smf.logit(formula=formula, data=data, missing="raise").fit(
        disp=False, cov_type="HC1"
    )
    if not result.mle_retvals.get("converged", False):
        raise RuntimeError("Logit model did not converge.")
    return result


def model_fit_stats(result) -> dict[str, float]:
    y = np.asarray(result.model.endog)
    p = float(np.mean(y))
    ll_null = float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return {
        "N": int(result.nobs),
        "log_likelihood": float(result.llf),
        "AIC": float(result.aic),
        "BIC": float(result.bic),
        "McFadden_pseudo_R2": float(1 - result.llf / ll_null),
    }


def odds_ratio_frame(result) -> pd.DataFrame:
    ci = result.conf_int()
    rows = []
    for term, beta in result.params.items():
        rows.append(
            {
                "term": term,
                "predictor": TERM_LABELS.get(term, term),
                "OR": float(np.exp(beta)),
                "CI_low": float(np.exp(ci.loc[term, 0])),
                "CI_high": float(np.exp(ci.loc[term, 1])),
                "p_value": float(result.pvalues.loc[term]),
            }
        )
    return pd.DataFrame(rows)


def design_matrix_for_new_data(result, new_data: pd.DataFrame) -> np.ndarray:
    info = result.model.data.design_info
    matrix = build_design_matrices([info], new_data, return_type="dataframe")[0]
    return np.asarray(matrix, dtype=float)


def average_prediction_with_delta(result, new_data: pd.DataFrame) -> tuple[float, float, float]:
    X = design_matrix_for_new_data(result, new_data)
    beta = np.asarray(result.params, dtype=float)
    p = expit(X @ beta)
    estimate = float(np.mean(p))
    gradient = np.mean((p * (1 - p))[:, None] * X, axis=0)
    cov = np.asarray(result.cov_params(), dtype=float)
    se = float(np.sqrt(gradient @ cov @ gradient))
    return estimate, estimate - 1.959963984540054 * se, estimate + 1.959963984540054 * se


def continuous_ame(result, term: str) -> tuple[float, float, float, float]:
    X = np.asarray(result.model.exog, dtype=float)
    beta = np.asarray(result.params, dtype=float)
    names = list(result.params.index)
    j = names.index(term)
    p = expit(X @ beta)
    b = beta[j]
    ame = float(np.mean(p * (1 - p) * b))

    # Delta-method gradient for AME = mean[b_j * p(1-p)].
    w = p * (1 - p)
    dw_deta = w * (1 - 2 * p)
    gradient = np.mean((b * dw_deta)[:, None] * X, axis=0)
    gradient[j] += float(np.mean(w))
    cov = np.asarray(result.cov_params(), dtype=float)
    se = float(np.sqrt(gradient @ cov @ gradient))
    z = ame / se
    p_value = float(math.erfc(abs(z) / math.sqrt(2)))
    q = 1.959963984540054
    return ame, ame - q * se, ame + q * se, p_value


def significance_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def ensure_output_dirs(root: str | Path) -> dict[str, Path]:
    root = Path(root)
    dirs = {
        "tables": root / "outputs" / "tables",
        "figures": root / "outputs" / "figures",
        "diagnostics": root / "outputs" / "diagnostics",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs
