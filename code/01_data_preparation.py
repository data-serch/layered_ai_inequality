from __future__ import annotations

import argparse
from pathlib import Path

from common import ensure_output_dirs, load_analysis_data, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the restricted input data and reconstruct the analytical variables.")
    parser.add_argument("--data", required=True, help="Path to the authorized cleaned coded workbook.")
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()

    root = Path(args.root)
    dirs = ensure_output_dirs(root)
    df = load_analysis_data(args.data)

    validation = {
        "observations": int(len(df)),
        "declared_ai_use": int((df["ai_use_status"] == 0).sum()),
        "declared_non_use": int((df["ai_use_status"] == 1).sum()),
        "uncertainty": int((df["ai_use_status"] == 2).sum()),
        "high_comfort": int(df["high_ai_comfort"].fillna(0).sum()),
        "very_comfortable": int(df["very_comfortable"].fillna(0).sum()),
        "perceived_productivity_gain": int(df["perceived_productivity_gain"].fillna(0).sum()),
        "other_selected_declared_users": int(((df["declared_ai_user"] == 1) & df["P19_98"].eq(1)).sum()),
        "other_only_declared_users": int(df["p19_other_only_user"].sum()),
        "age_mean": float(df["age_years"].mean()),
        "age_population_sd": float(df["age_years"].std(ddof=0)),
    }
    save_json(validation, dirs["diagnostics"] / "data_validation.json")
    print("Data validation passed.")
    print(validation)


if __name__ == "__main__":
    main()
