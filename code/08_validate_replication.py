from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd


def assert_close(label: str, observed: float, expected: float, tol: float = 5e-4) -> dict:
    ok = bool(np.isclose(observed, expected, atol=tol, rtol=0))
    return {"check": label, "observed": float(observed), "expected": float(expected), "tolerance": tol, "passed": ok}


def main() -> None:
    parser = argparse.ArgumentParser(description="Check replicated headline results against the manuscript values.")
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()
    root = Path(args.root)
    tables = root / "outputs" / "tables"
    diagnostics = root / "outputs" / "diagnostics"

    checks = []

    validation = json.loads((diagnostics / "data_validation.json").read_text(encoding="utf-8"))
    for key, expected in {
        "observations": 1200,
        "declared_ai_use": 600,
        "declared_non_use": 517,
        "uncertainty": 83,
        "high_comfort": 477,
        "very_comfortable": 241,
        "perceived_productivity_gain": 362,
        "other_only_declared_users": 8,
    }.items():
        checks.append(assert_close(key, validation[key], expected, 0))

    fit = pd.read_csv(tables / "table3_model_fit.csv").set_index("model")
    checks.extend([
        assert_close("Model 1 AIC", fit.loc["Model 1", "AIC"], 1500.263232, 1e-5),
        assert_close("Model 2 AIC", fit.loc["Model 2", "AIC"], 1422.622189, 1e-5),
        assert_close("Model 3 AIC", fit.loc["Model 3", "AIC"], 1419.860186, 1e-5),
    ])

    fig1 = pd.read_csv(tables / "figure1_adjusted_probabilities.csv").set_index("socioeconomic_position")
    for label, expected in {"A/B": .6979, "C+": .6433, "C/C-": .4594, "D+/D/E": .3916}.items():
        checks.append(assert_close(f"Figure 1 {label}", fig1.loc[label, "probability"], expected, 6e-4))

    fig2 = pd.read_csv(tables / "figure2_average_marginal_effects.csv").set_index("measure")
    for label, expected in {
        "Overall digital diversity": .1361,
        "Productive-educational": .0741,
        "Transactional": .0634,
        "Entertainment": .0445,
    }.items():
        checks.append(assert_close(f"Figure 2 {label}", fig2.loc[label, "AME"], expected, 6e-4))

    table5 = pd.read_csv(tables / "table5_user_evaluations_full.csv")
    def or_value(model: str, term: str) -> float:
        row = table5.loc[(table5["model"] == model) & (table5["term"] == term)]
        return float(row.iloc[0]["OR"])

    checks.extend([
        assert_close("High comfort productive-educational OR", or_value("High comfort", "productive_educational_repertoire_z_model"), 1.447546, 1e-5),
        assert_close("Very comfortable productive-educational OR", or_value("Very comfortable", "productive_educational_repertoire_z_model"), 1.543203, 1e-5),
        assert_close("Productivity Model 2 somewhat comfortable OR", or_value("Perceived productivity Model 2", "C(comfort_5cat_user, Treatment(reference=3))[T.4]"), 2.359257, 1e-5),
        assert_close("Productivity Model 2 very comfortable OR", or_value("Perceived productivity Model 2", "C(comfort_5cat_user, Treatment(reference=3))[T.5]"), 9.281068, 1e-5),
        assert_close("Productivity Model 2 technology diversity OR", or_value("Perceived productivity Model 2", "ai_technology_diversity_z_model"), 1.167363, 1e-5),
    ])

    fig3 = pd.read_csv(tables / "figure3_adjusted_productivity_probabilities.csv").set_index("comfort_label")
    for label, expected in {"Neutral": .3454, "Somewhat comfortable": .5385, "Very comfortable": .8081}.items():
        checks.append(assert_close(f"Figure 3 {label}", fig3.loc[label, "probability"], expected, 6e-4))

    khb_path = tables / "table4_khb_decomposition.csv"
    if khb_path.exists():
        khb = pd.read_csv(khb_path)
        def khb_value(spec: str, gap: str, col: str) -> float:
            return float(khb.loc[(khb["Digital specification"] == spec) & (khb["Gap"] == gap), col].iloc[0])
        checks.extend([
            assert_close("KHB overall women component", khb_value("Overall digital diversity", "Women", "Decomposed component b"), -0.078401, 1e-5),
            assert_close("KHB overall age component", khb_value("Overall digital diversity", "Age, 1-SD increase", "Decomposed component b"), 0.099827, 1e-5),
            assert_close("KHB repertoires women component", khb_value("Five digital repertoires", "Women", "Decomposed component b"), -0.105528, 1e-5),
            assert_close("KHB repertoires age component", khb_value("Five digital repertoires", "Age, 1-SD increase", "Decomposed component b"), 0.066811, 1e-5),
        ])

    out = pd.DataFrame(checks)
    out.to_csv(diagnostics / "replication_validation.csv", index=False)
    failures = out.loc[~out["passed"]]
    if not failures.empty:
        print(failures.to_string(index=False))
        raise SystemExit(f"Replication validation failed for {len(failures)} checks.")
    print(f"Replication validation passed: {len(out)} checks.")


if __name__ == "__main__":
    main()
