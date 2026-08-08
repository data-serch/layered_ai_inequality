# Layered AI Inequality - replication package

Replication materials for **“Layered AI Inequality. Digital Repertoires, AI-Use Classification, and User Evaluations in Mexico.”**

**Authors**
- Sergio A. Bárcena Juárez - ORCID: https://orcid.org/0000-0002-4860-6699
- Julio César Vega Gómez

## Contents

The repository reproduces the principal quantitative analyses reported in the manuscript:

- Table 1: composition and ranges of the digital repertoire measures
- Table 2: descriptive characteristics by AI-use classification
- Table 3: binary logit models of declared AI adoption
- Figure 1: adjusted probabilities of declared AI use by socioeconomic position
- Figure 2: average marginal effects of overall digital diversity and the five digital repertoires
- multinomial models comparing declared use, declared non-use, and uncertainty
- Table 4: Karlson-Holm-Breen decompositions of gender, age, and socioeconomic-position coefficients
- Table 5: comfort and perceived work-productivity models among declared AI users
- Figure 3: adjusted probabilities of perceived work productivity by comfort with generative AI
- robustness checks for age functional form, uncertainty influence, exploratory interactions, multicollinearity, and the residual `other` technology category

The manuscript-to-code correspondence is listed in `MANUSCRIPT_OUTPUT_MAP.md`.

## Data access

The survey microdata are not included in this repository. They were supplied by a third-party data provider for academic research purposes, and the authors do not hold public redistribution rights. See `DATA_AVAILABILITY.md` and `data/README.md`.

The scripts require an authorized local copy of the cleaned coded survey workbook. The workbook must contain the worksheet `datos_limpios_codigos`. The public code reconstructs the analytical variables from the coded survey items; it does not require the authors' intermediate analytical workbook.

## Computational environment

The analyses use Python 3.11.5. Package versions are pinned in `requirements.txt` and `environment.yml`. The KHB bootstrap uses the fixed seed `20260711` and 1,000 respondent-level nonparametric bootstrap replications in the full replication.

## Running the replication

From the repository root, create the environment and install the required packages:

```bash
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
```

Place an authorized copy of the cleaned coded workbook in the local `data/` directory, for example as `data/survey_data.xlsx`, and run:

```bash
python code/run_all.py --data data/survey_data.xlsx
```

The default KHB run uses 1,000 valid paired bootstrap replications. A shorter run can be used only as a computational check:

```bash
python code/run_all.py --data data/survey_data.xlsx --bootstrap 25
```

A complete replication of the reported KHB uncertainty estimates requires the default 1,000 replications.

## Output structure

Generated files are written to:

- `outputs/tables/`
- `outputs/figures/`
- `outputs/diagnostics/`

The repository includes reference outputs from the full analysis. No script writes row-level microdata to the public output directories.

## Analytical scope

The code preserves the distinctions used in the manuscript. Uncertainty is not treated as AI literacy or verified AI exposure. Comfort is a subjective assessment of manageability, not demonstrated competence. Perceived work productivity is self-reported rather than observed performance. Digital repertoire measures capture breadth and functional composition, not frequency, intensity, skill, or mastery. KHB decompositions describe cross-sectional coefficient attenuation or suppression and are not interpreted as causal mediation.
