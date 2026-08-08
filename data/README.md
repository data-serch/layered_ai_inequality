# Restricted data directory

The survey microdata are not distributed with this repository because the authors do not hold redistribution rights.

Authorized users can place a local copy of the cleaned coded survey workbook in this directory and pass its path with the `--data` option. For example:

```bash
python code/run_all.py --data data/survey_data.xlsx
```

The workbook must contain the worksheet `datos_limpios_codigos`. The scripts reconstruct the analytical measures used in the manuscript from the coded survey items. No public script requires the authors' intermediate analytical workbook.
