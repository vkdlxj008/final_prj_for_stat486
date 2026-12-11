# Titanic Survival Prediction: Travel Companions and Synthetic Data

**Team:** Corbin Christiansen, Jun Kim, Eli Barnes  
**Route:** B, Kaggle competition with two meaningfully different pipelines  
**Plan:** [project_plan.md](project_plan.md)

**Question:** Does knowing what happened to a passenger's travel companions improve Titanic survival prediction beyond the passenger's own characteristics?

**Final report:** [report.md](report.md) ([PDF](report_overleaf.pdf))

## Checkpoint summaries

### Nov 5, 2026: Data and reference result

**Status: in progress. No baseline or pipeline results yet.**

#### Instructor feedback

The instructor said the Titanic data are fine but overused, liked the family approach, and suggested going beyond improving prediction, for example with generative sampling, clustering, or detailed EDA.

**Proposed response (not final):** Keep the two-pipeline comparison and add a generative sampling study. It would ask whether a model that generates passengers independently misses survival dependence within travel groups that a group-level model captures. Diffusion models are one candidate, compared with a simpler reference model. We will finalize this design after the Pipeline 1 result.

#### Data

- **Source:** Kaggle's Titanic competition data: 891 labeled training rows and 418 unlabeled test rows. One row is one passenger.
- **Access:** Each team member accepts the competition rules and downloads the data from Kaggle.
- **Known issues:** `Age` and `Cabin` have many missing values. Surnames and tickets are imperfect indicators of who traveled together.
- **Remaining:** Confirm the competition rules and license, add `data/README.md`, and keep raw data out of the repository unless the rules allow it.

#### Evaluation plan

- **Comparison:** Repeated stratified 5-fold cross-validation, using the same folds for every method. Whole ticket groups will also be held out as a stability check.
- **Metrics:** Accuracy, the competition metric, and log loss, which shows whether predicted probabilities improve.
- **Leakage controls:** Fit imputation and encoding inside each training fold. Compute group survival features from training-fold labels only, and exclude the passenger's own label.
- **Local validation before Kaggle:** Record each cross-validation result, along with its command, configuration, and commit, in `results/runs.csv` before submitting. With only 418 test passengers, small Kaggle score differences may not be meaningful.

#### First runnable result

| Method | CV accuracy | CV log loss | Kaggle score |
|---|---|---|---|
| Sex-only reference (`gender_submission.csv`) | TBD | TBD | TBD |
| Pipeline 1 (passenger-level features, gradient-boosted trees) | TBD | TBD | TBD |

- **Code and output:** TBD
- **Rerun command:** TBD
- **What it suggests:** TBD, after the first run.
- **Next:** Run Pipeline 1, then add leakage-safe ticket and surname group features for Pipeline 2 and compare fold-by-fold differences.

### Oct 27, 2026: Project plan (updated Nov 2, 2026)

Chose Route B with Kaggle Titanic. Pipeline 1 uses passenger-level features, and Pipeline 2 adds ticket and surname group features, including the survival rate of known companions. We expect a small improvement, which may be too small to distinguish from noise. See [project_plan.md](project_plan.md).


### Nov 12, 2026: Working investigation

**Status:** Local evaluation framework, sex-only reference, and Pipeline 1 run end to end. First Kaggle submission made from Pipeline 1.

#### What runs now
- **Code:** `src/final_prj_for_stat486/` (`evaluate.py`, `features.py`, `models.py`, `run.py`)
- **Configs:** `configs/sex_only.toml`, `configs/pipeline1.toml`
- **Rerun:**

uv run python -m final_prj_for_stat486.run --config configs/sex_only.toml
uv run python -m final_prj_for_stat486.run --config configs/pipeline1.toml

- **Outputs:** fixed folds in `results/folds_5x5_seed486.csv`, per-fold scores in `results/fold_scores/`, run log in `results/runs.csv`, submissions in `submissions/`

#### Local validation
Repeated stratified 5-fold CV (5 repeats, 25 folds, seed 486), with the same folds for every method. Imputation and encoding are fit inside each training fold. Sex-only probabilities are the training-fold survival rate by sex, so its hard predictions match Kaggle's `gender_submission.csv`.

| Method | Commit | CV accuracy (sd) | CV log loss (sd) | Train acc | Kaggle score |
|---|---|---|---|---|---|
| Sex-only reference | a123cf9 | 0.787 (0.029) | 0.517 (0.037) | 0.787 | TBD |
| Pipeline 1 (RF, passenger features + Title) | a123cf9 | 0.812 (0.031) | 0.801 (0.314) | 0.984 | 0.78708 |

Pipeline 1 features: `Pclass, Sex, Age, SibSp, Parch, Fare, Embarked, Title`. Model: `RandomForestClassifier(n_estimators=100, random_state=42)`.

#### What it shows
- **Accuracy:** Pipeline 1 beats sex-only by +2.5 points on average and wins on 20 of 25 folds.
- **Log loss:** Pipeline 1 is much worse (wins on only 4 of 25 folds). The unrestricted RF is overconfident: train accuracy is 98%, and confident wrong predictions inflate log loss. Kaggle scores only accuracy, so this problem is invisible on the leaderboard.

#### Next
- Pipeline 2: add leakage-safe ticket and surname group features. Before that, decide whether to fix RF overconfidence separately (e.g., `min_samples_leaf` or calibration), so the effect of the group features is not confounded with a calibration change.
- Add the ticket-group holdout as a stability check.

### Nov 19, 2026: Evidence and interpretation

**Status:** Gradient Boosting and Random Forest are compared on a held-out 20% split; next work will address overfitting and regularize the models.

#### Route B evidence

The substantive design change was replacing the grid-searched model with Gradient Boosting. The updated comparison is in [the baseline notebook](project_baseline.ipynb), with the 80/20 train/test split and model results recorded there. Gradient Boosting improved on the grid-search result and available Kaggle validation, but it did not improve on the baseline Random Forest's held-out accuracy.

| Method | Train accuracy | Test accuracy | Comparison |
|---|---:|---:|---|
| Grid search / tuned RF | - | 81.56% | Tuned cross-validation accuracy: 79.64% |
| Gradient Boosting | 91.71% | 83.80% | Improved over grid search and the available Kaggle result |
| Baseline Random Forest | 98.31% | 84.36% | 0.56 percentage points above Gradient Boosting on the held-out split |

Supporting outputs: [baseline notebook](project_baseline.ipynb) and [submission history](submissions/pipeline1.csv). The existing Pipeline 1 implementation and run command remain documented above; its configuration is [configs/pipeline1.toml](configs/pipeline1.toml), and the run log is [results/runs.csv](results/runs.csv).

#### Interpretation

Both ensembles fit the training data substantially better than the held-out split: Gradient Boosting had a 7.91-point train/test gap, while Random Forest had a larger 13.95-point gap. This is evidence of variance and overfitting, especially for Random Forest. It also makes model choice less decisive than a single accuracy value suggests: the held-out test accuracies differ by only 0.56 percentage points.

The gradient-boosted model is therefore not a clear winner despite improving training accuracy and beating the grid-search result. We will test regularization and simpler models next, using feature selection and methods such as limiting tree depth, adding minimum leaf requirements, or increasing regularization, while preserving the same folds and comparison structure.

### Dec 3, 2026: Current takeaways and project gaps

#### Current comparison and main takeaways

For the current model comparison, we refer to the Random Forest as Pipeline 1 and Gradient Boosting as Pipeline 2. In `project_baseline.ipynb`, both models use the same ticket-based companion features, ticket group size, and preprocessing; the estimator is the main difference. This is a change from the original plan, which proposed comparing passenger-only features with companion features.

On the notebook's single 80/20 split:

| Model | Train accuracy | Held-out accuracy | Train/held-out gap |
|---|---:|---:|---:|
| Gradient Boosting | 91.71% | 83.80% | 7.91 percentage points |
| Random Forest | 98.31% | 84.36% | 13.95 percentage points |

Random Forest scored 0.56 percentage points higher on this split, while Gradient Boosting had the smaller train/held-out gap. The accuracy difference is small and comes from one split, so it is not enough to conclude that Random Forest is reliably better. Both models fit the training data better than the held-out data, especially Random Forest.

The separate repeated-cross-validation run in `results/runs.csv` found 0.812 mean accuracy for the configured Random Forest and 0.787 for the sex-only reference. However, that runner's Pipeline 1 uses passenger features and Title, while the notebook comparison uses ticket companion features; these results use different evaluation designs and should not be combined as if they were one experiment. The CV run also found worse log loss for Random Forest than for the sex-only reference (0.801 vs. 0.517), indicating that its probability estimates need attention.

#### Gaps to close

- **Reproducible Gradient Boosting run:** The notebook trains Gradient Boosting, but the reusable `src/final_prj_for_stat486/run.py` runner currently has configs only for the sex-only reference and Random Forest. There is no Gradient Boosting config or runner command, and the runner does not currently apply the notebook's companion-feature workflow.
- **Comparable validation:** The notebook reports a single 80/20 split (alongside grid-search CV), while the reusable runner uses repeated stratified 5-fold CV. Run both pipelines through the same documented validation design before making a strong model-performance claim.
- **Kaggle evidence for both pipelines:** The README records a 0.78708 Kaggle score for the earlier Pipeline 1 run, but `results/runs.csv` has blank Kaggle-score fields. The notebook's upload cell submits `submissions/pipeline1.csv` and `submissions/sex_only.csv`, not a distinct Gradient Boosting output. Record the individual Kaggle result links, scores, submission files, and generating commands for both model pipelines; verify each submission was accepted and scored.
- **Clarify the research question:** The notebook applies companion features to both estimators, so its RF-versus-GB comparison does not show whether companion information improves prediction. Either revise the project question to focus on comparing the two modeling approaches, or add a controlled comparison with and without companion features.
- **Data and verification:** Add the planned data-source, access, and competition-rule notes in `data/README.md`. Add focused automated checks for the companion-feature behavior and the required Kaggle submission columns/IDs.

#### Synthetic data study (Gaussian copula)

**Status:** Responds to the Nov 5 instructor feedback (go beyond prediction, e.g. generative sampling). A Gaussian-copula generator runs end to end in [`synthetic_copula.ipynb`](synthetic_copula.ipynb). Outputs are in [`results/synth/`](results/synth/).

##### Question
Does a generator that creates passengers independently lose the survival dependence among passengers on the same Ticket? Does adding a shared Ticket-level latent recover it, along with the gain from Ticket companion features?

##### Design
- **Generator:** latent Gaussian copula fit on the 891 training rows. Latent correlations are estimated by maximum likelihood (polychoric for two ordinal variables, polyserial for continuous–ordinal, Pearson on normal scores for two continuous).
- **Ticket skeleton:** tickets, group sizes, and the group variables `Pclass`, `Fare`, `Embarked` are kept from the real data. Only `Sex`, `Age`, `SibSp`, `Parch`, `Survived` are generated. `Title` is excluded because synthetic rows have no names.
- **Two generators.** They differ only in the shared term $v_g$:
  - **G0** (members independent): $z_i = B z_g + r$, with $r \sim N(0, S)$.
  - **G1** (shared Ticket latent): $z_i = B z_g + v_g + w$, with $v_g \sim N(0, S_b)$ and $w \sim N(0, S - S_b)$.

  Both give $\mathrm{Cov}(z_i \mid z_g) = S$, so G0 and G1 have the same passenger-level distribution.
- **Metrics**
  - **M1 (primary):** share of same-Ticket pairs with equal `Survived`, weighted equally per ticket. The real-data value has a 95% ticket-bootstrap CI.
  - **M2:** does the synthetic data reproduce the companion-feature gain? $\Delta$ = log loss(P2) − log loss(P1-reg). P1-reg is an RF with `min_samples_leaf=5` on passenger features; P2 is the same RF plus companion features. Each dataset uses the same protocol: stratified 5-fold CV, 20 seeds. $D_M = |\Delta_{syn} - \Delta_{real}|$.
  - **$\rho_k$:** within-Ticket residual correlation for each variable, with a 95% ticket-bootstrap CI.
  - Train-on-synthetic, test-on-real (TSTR) is not used. Real validation passengers have no link to synthetic companions, so the companion features cannot be tested that way.

##### Evidence

**M1: within-Ticket survival concordance** ([`results/synth/m1.csv`](results/synth/m1.csv))

| Data | Ticket-weighted | Pair-weighted |
|---|---|---|
| Real | **0.688** [0.617, 0.764] | 0.761 [0.674, 0.841] |
| G0 (no shared latent) | 0.577 [0.513, 0.644] | 0.570 |
| G1 (shared Ticket latent) | **0.714** [0.627, 0.784] | 0.718 |
| Independence | 0.527 | 0.527 |

Brackets: ticket bootstrap for real data, range over 20 seeds for G0/G1.

**M2: companion-feature gain** ([`results/synth/m2.csv`](results/synth/m2.csv), 20 seeds)

| Data | Δ log loss (P2 − P1-reg) | Seeds where P2 is better | $D_M$ |
|---|---|---|---|
| Real | **−0.0162** | 20 / 20 | – |
| G0 | +0.0014 | 7 / 20 | 0.0176 |
| G1 | **−0.0157** | 20 / 20 | **0.0005** |

**$\rho_k$** ([`results/synth/rho.csv`](results/synth/rho.csv)): `Survived` 0.45 [0.26, 0.64], `SibSp` 0.65, `Parch` 0.72, `Age` 0.11, `Sex` 0.04.

**Passenger-level fidelity:** G0 and G1 match the real survival rate (0.38), female share, and survival by sex (female 0.74, male 0.19). The fidelity table is in Section 4 of the notebook.

##### Interpretation
- **Sharing class, fare, and port explains little of the within-Ticket dependence.** G0 raises concordance only from 0.527 (independence) to 0.577. A shared Ticket latent (G1) brings it into the real CI.
- **The companion-feature gain depends on that dependence.** With G1 data, P2 beats P1-reg by about the same amount as on real data. With G0 data, the gain disappears.
- **This partly answers the gap "Clarify the research question" above.** On real data, under the same RF, adding companion features improves log loss in all 20 seeds. Δ log loss is −0.016, while the accuracy difference is +0.3 points.
- **Limitations**
  - Child survival is too low in synthetic data (real 0.57, synthetic 0.44–0.46). The copula is linear in latent space and cannot capture the nonlinear age effect. This affects G0 and G1 equally, so it does not bias their comparison.
  - The `Sex` within-Ticket correlation is negative before projection (−0.115, e.g. married couples). A shared latent cannot represent negative within-group correlation, so it is clipped to 0.
  - G0/G1 intervals reflect generation noise only. Uncertainty in the generator's fit appears only in the $\rho_k$ CIs.
  - $\rho_{Survived}$ is not a causal effect of the Ticket. It is dependence that class, fare, and port do not explain, which includes family ties and location on board.

##### Next
- Consider a higher-capacity row-level generator (CTGAN/TVAE) as a second G0. If it also misses the dependence, the cause is the row-independence assumption, not model capacity.
- Note group-level deep generators (e.g. permutation-equivariant set or graph models) as future work. Only 134 multi-member tickets exist, so they would likely memorize.

#### Reproduction available now

The committed environment is defined by `pyproject.toml` and `uv.lock` (Python 3.11 or newer). From the repository root, with `uv` installed and `data/train.csv` and `data/test.csv` available, create the project environment from the lock file:

```powershell
uv sync --locked
```

Run the supported sex-only reference and Random Forest pipeline:

```powershell
uv run python -m final_prj_for_stat486.run --config configs/sex_only.toml
uv run python -m final_prj_for_stat486.run --config configs/pipeline1.toml
```

Each command invokes `main()` in `src/final_prj_for_stat486/run.py`. The runner reads the selected TOML config, loads or reuses the saved folds, calls `cross_validate()` to calculate fold metrics, fits the configured estimator on all training rows, and writes a submission CSV. It also writes per-fold scores under `results/fold_scores/` and appends the run details to `results/runs.csv`. The sex-only and Random Forest commands write `submissions/sex_only.csv` and `submissions/pipeline1.csv`, respectively. They generate local files; they do not upload them to Kaggle.

To reproduce the notebook's model comparison, open `project_baseline.ipynb` in VS Code, select the project's `.venv` Python environment as its kernel, and run the cells from top to bottom. This executes the notebook's 80/20 split, grid search, Gradient Boosting and Random Forest fits, and metric displays. Kaggle credentials are only needed if running its Kaggle upload cell; that cell uploads the two filenames listed there, not a separate Gradient Boosting submission.

These commands and notebook steps do not yet provide one reproducible CLI run for Gradient Boosting or a separate Gradient Boosting submission. Add and verify that run path before listing it as a reproducible pipeline.

To reproduce the synthetic data study, open [`synthetic_copula.ipynb`](synthetic_copula.ipynb) with the same `.venv` kernel and run all cells (about 3–5 minutes). The notebook needs only `data/train.csv`; `CompanionFeatures` is defined inside it. It writes `m1.csv`, `m2.csv`, `m2_folds.csv` and `rho.csv` to `results/synth/`, and the 40 synthetic datasets to `results/synth/datasets/`.
