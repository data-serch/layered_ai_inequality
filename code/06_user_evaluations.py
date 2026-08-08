from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (
    COMFORT_FORMULAS,
    COMFORT_LABELS,
    PRODUCTIVITY_FORMULAS,
    average_prediction_with_delta,
    ensure_output_dirs,
    fit_logit,
    load_analysis_data,
    model_fit_stats,
    odds_ratio_frame,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce comfort and perceived work-productivity models among declared AI users.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()

    root = Path(args.root)
    dirs = ensure_output_dirs(root)
    df = load_analysis_data(args.data)
    users = df.loc[df["declared_ai_user"].eq(1)].copy()
    users["comfort_5cat_user"] = users["comfort_5cat_user"].astype(int)

    models = {}
    for name, formula in COMFORT_FORMULAS.items():
        models[name] = fit_logit(formula, users)
    for name, formula in PRODUCTIVITY_FORMULAS.items():
        models[f"Perceived productivity {name}"] = fit_logit(formula, users)

    frames = []
    fit_rows = []
    for name, result in models.items():
        frame = odds_ratio_frame(result)
        frame.insert(0, "model", name)
        frames.append(frame)
        stats = model_fit_stats(result)
        stats["model"] = name
        stats["positive_cases"] = int(np.asarray(result.model.endog).sum())
        fit_rows.append(stats)

    pd.concat(frames, ignore_index=True).to_csv(dirs["tables"] / "table5_user_evaluations_full.csv", index=False)
    pd.DataFrame(fit_rows).to_csv(dirs["tables"] / "table5_model_fit.csv", index=False)

    productivity2 = models["Perceived productivity Model 2"]
    probability_rows = []
    for code, label in COMFORT_LABELS.items():
        new = users.copy()
        new["comfort_5cat_user"] = code
        estimate, low, high = average_prediction_with_delta(productivity2, new)
        probability_rows.append({
            "comfort_category": code,
            "comfort_label": label,
            "n_observed": int((users["comfort_5cat_user"] == code).sum()),
            "probability": estimate,
            "CI_low": low,
            "CI_high": high,
        })
    figure3 = pd.DataFrame(probability_rows)
    figure3.to_csv(dirs["tables"] / "figure3_adjusted_productivity_probabilities.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    yerr = np.vstack([
        figure3["probability"] - figure3["CI_low"],
        figure3["CI_high"] - figure3["probability"],
    ]) * 100
    ax.errorbar(
        figure3["comfort_label"],
        figure3["probability"] * 100,
        yerr=yerr,
        fmt="o",
        capsize=3,
    )
    ax.set_ylabel("Adjusted probability of improved work productivity (%)")
    ax.set_xlabel("Comfort with generative AI")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(dirs["figures"] / "figure3_productivity_by_comfort.png", dpi=300)
    fig.savefig(dirs["figures"] / "figure3_productivity_by_comfort.svg")
    plt.close(fig)

    focal_terms = [
        "productive_educational_repertoire_z_model",
        "transactional_repertoire_z_model",
        "social_communication_repertoire_z_model",
        "C(comfort_5cat_user, Treatment(reference=3))[T.4]",
        "C(comfort_5cat_user, Treatment(reference=3))[T.5]",
        "ai_technology_diversity_z_model",
        "age_z_model",
    ]
    full = pd.concat(frames, ignore_index=True)
    print(full.loc[full["term"].isin(focal_terms), ["model", "predictor", "OR", "CI_low", "CI_high", "p_value"]].to_string(index=False))
    print("\nFigure 3 probabilities")
    print(figure3.to_string(index=False))


if __name__ == "__main__":
    main()
