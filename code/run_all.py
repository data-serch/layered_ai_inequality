from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full replication pipeline in manuscript order.")
    parser.add_argument("--data", required=True, help="Authorized cleaned coded workbook.")
    parser.add_argument("--bootstrap", type=int, default=1000, help="Number of valid paired KHB bootstrap replications.")
    parser.add_argument("--skip-loo", action="store_true", help="Skip the uncertainty leave-one-out influence check.")
    args = parser.parse_args()

    code_dir = Path(__file__).resolve().parent
    root = code_dir.parent

    commands = [
        ["01_data_preparation.py", "--data", args.data, "--root", str(root)],
        ["02_descriptive_results.py", "--data", args.data, "--root", str(root)],
        ["03_declared_adoption.py", "--data", args.data, "--root", str(root)],
        ["04_uncertainty_multinomial.py", "--data", args.data, "--root", str(root)],
        ["05_khb.py", "--data", args.data, "--root", str(root), "--bootstrap", str(args.bootstrap)],
        ["06_user_evaluations.py", "--data", args.data, "--root", str(root)],
        ["07_robustness_checks.py", "--data", args.data, "--root", str(root)],
        ["08_validate_replication.py", "--root", str(root)],
    ]
    if args.skip_loo:
        commands[3].append("--skip-loo")

    for command in commands:
        script = code_dir / command[0]
        print(f"\n==> {script.name}")
        subprocess.run([sys.executable, str(script), *command[1:]], check=True)

    print("\nReplication pipeline completed successfully.")


if __name__ == "__main__":
    main()
