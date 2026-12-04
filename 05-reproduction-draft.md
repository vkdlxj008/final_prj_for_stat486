# Reproduction Draft

**Checkpoint:** December 3, 2026, by 11:59 PM Mountain Time  
**Team:** Corbin Christiansen, Jun Kim, Eli Barnes  
**Route:** B  
**Date:** 12/03/2026

This file is optional supporting material. The dated README entry is the main record.

## Environment and data

- **Environment:** [`pyproject.toml`](pyproject.toml) and [`uv.lock`](uv.lock), Python 3.11. From the repository root:

  ```powershell
  uv sync --locked
  ```

- **Data:** Kaggle Titanic `train.csv` (891 rows) and `test.csv` (418 rows) in `data/`. Each member accepts the competition rules on Kaggle.
- **Notebooks:** open in VS Code and select the project's `.venv` (Python 3.11) as the kernel. If VS Code does not list it, enter the path `.venv\Scripts\python.exe`.
- **Korean Windows:** the notebooks call `sklearn.set_config(display='text')`, which avoids a `cp949` decode error when sklearn renders estimators.

## What can be reproduced now

| Result | How to run | Outputs | Time |
|---|---|---|---|
| Sex-only reference, repeated 5-fold CV | `uv run python -m final_prj_for_stat486.run --config configs/sex_only.toml` | `results/runs.csv`, `results/fold_scores/`, `submissions/sex_only.csv` | < 1 min |
| Random Forest (Pipeline 1), repeated 5-fold CV | `uv run python -m final_prj_for_stat486.run --config configs/pipeline1.toml` | same, plus `submissions/pipeline1.csv` | < 1 min |
| RF vs Gradient Boosting with companion features, 80/20 split | [`project_baseline.ipynb`](project_baseline.ipynb), Run All | printed in the notebook | several minutes (grid search) |
| Synthetic data study (Gaussian copula, M1 / M2 / ρ) | [`synthetic_copula.ipynb`](synthetic_copula.ipynb), Run All | `results/synth/m1.csv`, `m2.csv`, `m2_folds.csv`, `rho.csv`, `datasets/` | 3–5 min |

### Synthetic data study

- **Self-contained:** `synthetic_copula.ipynb` needs only `data/train.csv`. `CompanionFeatures` is defined inside the notebook, so it does not depend on the version of `src/`.
- **Settings:** `SEEDS = 20` and `BOOT = 200` in the second cell. Lower them for a quick check; the reported numbers use the defaults.
- **Seeds:** generator seeds 0–19, bootstrap seed 486, RF `random_state=42`. A rerun on Dec 4 reproduced the Nov 19 draft numbers exactly.
- **Built-in checks**
  - Section 2 recovers a known correlation (true 0.80 → polychoric 0.804, naive Pearson 0.59).
  - Section 4 compares passenger-level fidelity: G0 and G1 should match the real data and each other.
- **Synthetic datasets:** each is saved as `results/synth/datasets/{G0,G1}_seed{00-19}.csv`. `PassengerId`, `Ticket`, `Pclass`, `Fare`, and `Embarked` are copied from the real data; `Sex`, `Age`, `SibSp`, `Parch`, and `Survived` are generated.

## Not yet reproducible from one command

- **Gradient Boosting** runs only in the notebook. There is no runner config and no separate GBM submission file. See the Dec 3 README entry.
- **Different validation designs.** The notebook uses one 80/20 split, while the runner uses repeated stratified 5-fold CV. Results from the two should not be combined.
