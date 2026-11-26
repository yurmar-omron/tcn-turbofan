# NASA C-MAPSS Remaining Useful Life Prediction

This project is a Python machine-learning workspace for exploring NASA's C-MAPSS turbofan engine degradation data and developing Remaining Useful Life (RUL) prediction experiments. The project is currently a scaffold; model and
training code will be added separately.

## Project layout

- `.github/` — GitHub Copilot project instructions and development conventions.
- `data/raw/` — Original C-MAPSS datasets and accompanying source documentation.
  Treat these files as immutable.
- `data/interim/` — Generated or transformed datasets used between raw inputs
  and later analysis or modeling steps.
- `notebooks/` — Exploratory analysis and interactive research notebooks.
- `functions/turbofan/` — Reusable Python package for the RUL workflow:
  - `config.py` — Shared configuration and experiment settings.
  - `data.py` — Loading and validating datasets.
  - `preprocessing.py` — Preparing sensor and RUL data for modeling.
  - `models/` — Model implementations, including the planned temporal
    convolutional network (`tcn.py`).
  - `training.py` — Model training workflows.
  - `evaluation.py` — Evaluation metrics and prediction analysis.
- `tests/` — Automated unit tests for the package.
- `experiments/fd001_tcn_v1/` — Outputs and configuration specific to the
  FD001 TCN experiment.
- `reports/figures/` — Figures generated for analysis and reports.

## Data

The raw dataset files are stored in `data/raw/`. Keep original data unchanged;
write derived datasets to `data/interim/` or another generated-data location.
Do not commit generated datasets or model checkpoints.

## Development

The project targets Python 3.12. Dependencies are organized in
`requirements.txt` and `requirements-dev.txt`. Tests will use `pytest`.
