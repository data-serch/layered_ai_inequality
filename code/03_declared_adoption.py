from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (
    ADOPTION_FORMULAS,
    SES_LABELS,
    TERM_LABELS,
    average_prediction_with_delta,
    continuous_ame,
    ensure_output_dirs,
    fit_logit,
    load_analysis_data,
    model_fit_stats,
    odds_ratio_frame,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce declared-adoption models and Figures 1-2.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()

    root = Path(args.root)
    dirs = ensure_output_dirs(root)
    df = load_analysis_data(args.data)

    models = {name: fit_logit(formula, df) for name, formula in ADOPTION_FORMULAS.items()}

    coefficient_frames = []
    fit_rows = []
    for name, result in models.items():
        frame = odds_ratio_frame(result)
        frame.insert(0, "model", name)
        coefficient_frames.append(frame)
        fit = model_fit_stats(result)
        fit["model"] = name
        fit_rows.append(fit)

    coefficients = pd.concat(coefficient_frames, ignore_index=True)
    coefficients.to_csv(dirs["tables"] / "table3_declared_adoption_full.csv", index=False)
    pd.DataFrame(fit_rows).to_csv(dirs["tables"] / "table3_model_fit.csv", index=False)

    model3 = models["Model 3"]
    ses_rows = []
    for code, label in SES_LABELS.items():
        new = df.copy()
        new["ses_amai"] = code
        estimate, low, high = average_prediction_with_delta(model3, new)
        ses_rows.append({"socioeconomic_position": label, "probability": estimate, "CI_low": low, "CI_high": high})
    fig1 = pd.DataFrame(ses_rows)
    fig1.to_csv(dirs["tables"] / "figure1_adjusted_probabilities.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    yerr = np.vstack([fig1["probability"] - fig1["CI_low"], fig1["CI_high"] - fig1["probability"]])
    ax.errorbar(fig1["socioeconomic_position"], fig1["probability"] * 100, yerr=yerr * 100, fmt="o", capsize=3)
    ax.set_ylabel("Adjusted probability of declared AI use (%)")
    ax.set_xlabel("Household socioeconomic position")
    ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(dirs["figures"] / "figure1_adjusted_probabilities.png", dpi=300)
    fig.savefig(dirs["figures"] / "figure1_adjusted_probabilities.svg")
    plt.close(fig)

    ame_specs = [
        ("Overall digital diversity", models["Model 2"], "overall_diversity_z_model"),
        ("Productive-educational", models["Model 3"], "productive_educational_repertoire_z_model"),
        ("Transactional", models["Model 3"], "transactional_repertoire_z_model"),
        ("Informational", models["Model 3"], "informational_repertoire_z_model"),
        ("Social and communication", models["Model 3"], "social_communication_repertoire_z_model"),
        ("Entertainment", models["Model 3"], "entertainment_repertoire_z_model"),
    ]
    ame_rows = []
    for label, result, term in ame_specs:
        estimate, low, high, p = continuous_ame(result, term)
        ame_rows.append({"measure": label, "AME": estimate, "CI_low": low, "CI_high": high, "p_value": p})
    fig2 = pd.DataFrame(ame_rows)
    fig2.to_csv(dirs["tables"] / "figure2_average_marginal_effects.csv", index=False)

    plot = fig2.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(plot))
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    x = plot["AME"].to_numpy() * 100
    xerr = np.vstack([(plot["AME"] - plot["CI_low"]).to_numpy(), (plot["CI_high"] - plot["AME"]).to_numpy()]) * 100
    ax.errorbar(x, y, xerr=xerr, fmt="o", capsize=3)
    ax.axvline(0, linestyle="--", linewidth=1)
    ax.set_yticks(y, plot["measure"])
    ax.set_xlabel("Average marginal effect on declared AI use (percentage points)")
    fig.tight_layout()
    fig.savefig(dirs["figures"] / "figure2_average_marginal_effects.png", dpi=300)
    fig.savefig(dirs["figures"] / "figure2_average_marginal_effects.svg")
    plt.close(fig)

    print(pd.DataFrame(fit_rows).set_index("model")[["N", "AIC", "BIC", "McFadden_pseudo_R2"]])
    print("\nFigure 1 probabilities")
    print(fig1)
    print("\nFigure 2 AMEs")
    print(fig2)


if __name__ == "__main__":
    main()
