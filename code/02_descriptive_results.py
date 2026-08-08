from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import REPERTOIRES, STATUS_LABELS, ensure_output_dirs, load_analysis_data


def fmt_n_pct(n: int, d: int) -> str:
    return f"{n} ({100*n/d:.1f})"


def fmt_mean_sd(s: pd.Series) -> str:
    return f"{s.mean():.2f} ({s.std(ddof=1):.2f})"


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the descriptive tables.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()

    root = Path(args.root)
    dirs = ensure_output_dirs(root)
    df = load_analysis_data(args.data)

    table1 = pd.DataFrame(
        [
            ["Productive-educational", "Work; email; administrative procedures; online courses or classes; job search or business networking; telemedicine", "0-6"],
            ["Transactional", "Online shopping; ride-hailing; banking or investment transactions; food purchases; cryptocurrency operations; bill payment", "0-6"],
            ["Informational", "Maps or location services; news or other relevant content", "0-2"],
            ["Social and communication", "Instant messaging; social media; dating or relationship-seeking; video calls", "0-4"],
            ["Entertainment", "Music, podcasts or radio; films or series; online gaming", "0-3"],
        ],
        columns=["Repertoire", "Included activities", "Possible range"],
    )
    table1.to_csv(dirs["tables"] / "table1_digital_repertoire_composition.csv", index=False)

    groups = {
        "Total sample (N=1200)": df,
        "Declared AI use (n=600)": df.loc[df["ai_use_status"] == 0],
        "Declared non-use (n=517)": df.loc[df["ai_use_status"] == 1],
        "Uncertainty (n=83)": df.loc[df["ai_use_status"] == 2],
    }

    rows: list[dict[str, str]] = []

    def add_row(panel: str, variable: str, values: dict[str, str]) -> None:
        row = {"Panel": panel, "Variable": variable}
        row.update(values)
        rows.append(row)

    for gender_code, label in [(1, "Women"), (2, "Men")]:
        add_row(
            "A. Sociodemographic composition",
            label,
            {name: fmt_n_pct(int((g["gender"] == gender_code).sum()), len(g)) for name, g in groups.items()},
        )

    add_row(
        "A. Sociodemographic composition",
        "Age, years",
        {name: fmt_mean_sd(g["age_years"]) for name, g in groups.items()},
    )

    for ses_code, label in [(1, "A/B"), (2, "C+"), (3, "C/C-"), (4, "D+/D/E")]:
        add_row(
            "A. Sociodemographic composition",
            f"Socioeconomic position: {label}",
            {name: fmt_n_pct(int((g["ses_amai"] == ses_code).sum()), len(g)) for name, g in groups.items()},
        )

    diversity_vars = [
        ("Overall digital diversity", "overall_digital_diversity"),
        ("Productive-educational repertoire", "productive_educational_repertoire"),
        ("Transactional repertoire", "transactional_repertoire"),
        ("Informational repertoire", "informational_repertoire"),
        ("Social and communication repertoire", "social_communication_repertoire"),
        ("Entertainment repertoire", "entertainment_repertoire"),
    ]
    for label, var in diversity_vars:
        add_row(
            "B. Digital diversity and repertoires",
            label,
            {name: fmt_mean_sd(g[var]) for name, g in groups.items()},
        )

    user_group = groups["Declared AI use (n=600)"]
    for label, var in [
        ("High comfort, categories 4-5", "high_ai_comfort"),
        ("Very comfortable, category 5", "very_comfortable"),
        ("Perceived work productivity", "perceived_productivity_gain"),
    ]:
        values = {name: "" for name in groups}
        values["Declared AI use (n=600)"] = fmt_n_pct(int(user_group[var].sum()), len(user_group))
        add_row("C. Outcomes among declared AI users", label, values)

    table2 = pd.DataFrame(rows)
    table2.to_csv(dirs["tables"] / "table2_descriptive_characteristics.csv", index=False)
    print(table2.to_string(index=False))


if __name__ == "__main__":
    main()
