# NASA C-MAPSS Remaining Useful Life Prediction

This project is a Python machine-learning workspace for exploring NASA's C-MAPSS turbofan engine degradation data and developing Remaining Useful Life (RUL) prediction experiments. It includes FD001 data preparation and a TCN training baseline.

## Project layout

- `.github/` — GitHub Copilot project instructions and development conventions.
- `data/raw/` — Original C-MAPSS datasets and accompanying source documentation.
  Treat these files as immutable.
- `data/interim/` — Generated or transformed datasets used between raw inputs
  and later analysis or modeling steps.
- `notebooks/` — Exploratory analysis and interactive research notebooks.
- `functions/turbofan/` — Reusable Python package for the RUL workflow:
  - `config.py` — Data preparation and training configuration.
  - `data.py` — Loading and validating datasets.
  - `preprocessing.py` — Preparing sensor and RUL data for modeling.
  - `models/` — Model implementations, including the temporal
    convolutional network (`tcn.py`).
  - `training.py` — Model training workflows.
  - `evaluation.py` — Evaluation metrics and prediction analysis.
- `tests/` — Automated unit tests for the package.
- `experiments/fd001_tcn_v1/` — Outputs and configuration specific to the
  FD001 TCN experiment.
- `reports/figures/` — Figures generated for analysis and reports.

## Data

Place the raw C-MAPSS dataset files in `data/raw/CMAPSSData/` before running
data preparation; the dataset is not tracked in Git. Keep original data unchanged;
write derived datasets to `data/interim/` or another generated-data location.
Do not commit generated datasets or model checkpoints.

## Development

The project targets Python 3.12. Install development dependencies with
`python -m pip install -r requirements-dev.txt`, and run tests from the project
root with `python -m pytest`.

### FD001 preparation

`load_fd001` reads `data/raw/CMAPSSData/` without changing the source files.
`prepare_fd001` splits engines before choosing nonconstant sensors and fitting
a robust scaler. It produces channel-first 30-cycle windows with early cycles
left-padded using the first observation. Training RUL is uncapped by default;
an optional `rul_cap` changes training targets only, while `true_rul` and all
evaluation targets remain uncapped.

The prepared result exposes all training and validation windows, final-cycle
validation windows, fixed pseudo-truncated validation windows, and one final
test window per engine. Pseudo-truncated endpoints are drawn from cycle 30
through the penultimate cycle; an engine too short for this rule raises an
error. Test labels are aligned by consecutive unit ID, starting at 1.

```python
from pathlib import Path

from functions.turbofan.config import PreparationConfig
from functions.turbofan.data import load_fd001
from functions.turbofan.preprocessing import (
    load_preparation,
    prepare_fd001,
    save_preparation,
)

data = load_fd001(Path("data/raw/CMAPSSData"))
prepared = prepare_fd001(data, PreparationConfig())
save_preparation(prepared, Path("data/interim/fd001_preparation"))

# To reproduce the same split, endpoints, features, and fitted scaler:
artifacts = load_preparation(Path("data/interim/fd001_preparation"))
reproduced = prepare_fd001(data, artifacts.config, artifacts)
```

Saving refuses to overwrite existing artifacts. Load joblib files only from
trusted sources because deserialization can execute code. The scaler is fitted
on unpadded training rows; as with the windows, longer engines contribute more
observations. Constant sensors are selected on training engines only, and the
scaler's standard zero-IQR handling is retained. The final validation cycle has
zero RUL and is a diagnostic rather than a proxy for the official test task.

### FD001 TCN baseline

The Milestone 2 baseline trains a causal PyTorch temporal convolutional network
on the saved 30-cycle windows. It exposes training, validation, and test
predictions while keeping the Milestone 1 preprocessing artifacts unchanged.
Training automatically uses CUDA when available and otherwise falls back to
CPU; CUDA data transfers use pinned batches and non-blocking copies.
The baseline notebook displays an existing experiment: it requires the saved
preparation artifacts and `experiments/fd001_tcn_v1/model.pt`, which is not
tracked in Git. Running notebooks also requires Jupyter and Matplotlib.

```bash
.venv/bin/python -m pytest tests/test_tcn.py tests/test_training.py tests/test_evaluation.py -q
.venv/bin/python -m jupyter nbconvert \
  --to notebook \
  --execute notebooks/exploration/03_fd001_tcn_baseline.ipynb \
  --ExecutePreprocessor.timeout=300 \
  --ExecutePreprocessor.kernel_name=copilot-turbofan
```
