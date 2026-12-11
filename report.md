# Titanic Survival Prediction: Travel Companions and Synthetic Data

**Team:** Corbin Christiansen, Jun Kim, Eli Barnes  
**Route:** B: Kaggle  
**Repository:** [[README]](https://github.com/vkdlxj008/final_prj_for_stat486/blob/main/README.md)

## Why we chose this project

We chose this project because we wanted to get a more in depth experience of the ML pipeline. The Kaggle competition allowed us to take a problem from start to finish and gave us freedom to make the decisions on how we were going to model the data. The Titanic dataset was a great choice because it was simple enough that it allowed us to focus on the ML aspects, but still give us a challenge.

Our question was: **does knowing what happened to a passenger's travel companions improve survival prediction beyond the passenger's own characteristics?** Passengers who shared a ticket often traveled as a family or group, so their outcomes may be linked. Survival differs sharply by group size: 30% for passengers traveling alone, 57–70% for groups of two or three, and 10% for groups of five or more (Figure 1).  

<p align="center"><img src="results/output7.png" width="100%"></p>

**Figure 1:** Survival rate by ticket group size in the training data. Whiskers: 95% Wilson interval.


## What we planned and what we did
We used Kaggle's Titanic data (891 labeled training passengers, 418 test passengers). We planned to compare two pipelines: passenger features only (Pipeline 1: class, sex, age, family counts, fare, port, and title) and the same features plus ticket companion features (Pipeline 2). The companion features are the survival rate of other passengers on the same ticket, computed from training labels only and excluding the passenger's own label, plus the number of known companions and the ticket group size. We evaluated with repeated stratified 5-fold cross-validation on fixed folds ([runner code](src/final_prj_for_stat486/)) and recorded accuracy and log loss. In the notebook, the comparison became Random Forest vs Gradient Boosting, with both using the companion features ([baseline notebook](project_baseline.ipynb)). After instructor feedback, we added a synthetic-data study ([notebook](synthetic_copula.ipynb)). It asks whether a Gaussian-copula generator keeps the survival dependence among passengers on the same ticket.   

## Challenges and decisions along the way

The Random Forest had higher accuracy than the sex-only reference but worse log loss, which showed it was overconfident. The notebook (80/20 split) and the runner (repeated 5-fold CV) used different validation designs, so we report their results separately. In the copula, simple correlations underestimated relationships between categorical variables, so we switched to polychoric correlations. The copula also could not represent negative within-ticket correlation, such as married couples having opposite sexes.

## Final outcomes

Repeated stratified 5-fold cross-validation (five repeats; 25 folds) gave the passenger-feature Random Forest **81.2% accuracy** (SD 3.1 percentage points), compared with **78.7%** (SD 2.9) for the sex-only reference; the Random Forest won 20 of 25 folds. Its log loss was worse (**0.801** versus **0.517**, where lower is better), and its 98.4% training accuracy indicates overfitting and overconfident probabilities (Figure 2). The earlier Pipeline 1 Kaggle submission scored **0.78708**. In a separate 80/20 notebook split using ticket-based companion features, Random Forest reached **84.36%** held-out accuracy versus **83.80%** for Gradient Boosting; the 0.56-point difference on one split is too small to establish a reliable winner. Gradient Boosting had a smaller train-to-test gap (7.91 versus 13.95 points). There is no verified Kaggle score for a distinct Gradient Boosting submission, so the models cannot be compared on Kaggle. See the [run log](results/runs.csv), [fold scores](results/fold_scores/), and [baseline notebook](project_baseline.ipynb).  

<p align="center"><img src="results/output6.png" width="72%"></p>

**Figure 2:** Fold-by-fold difference between the Random Forest and the sex-only reference (25 folds). The RF has higher accuracy but worse log loss in 16 of 25 folds.

The supporting Gaussian-copula study found that adding leakage-safe same-ticket companion outcomes to a regularized Random Forest reduced real-data log loss by **0.0162** in all 20 runs, with a 0.3-point accuracy increase. A synthetic generator with a shared ticket-level latent (G1) reproduced the real within-ticket survival concordance (0.714 versus 0.688; Figure 3) and log-loss gain (-0.0157 versus -0.0162; Figure 4); the independent-within-ticket generator (G0) did not (concordance 0.577; log-loss change +0.0014, better in 7 of 20 runs). This supports the value of modeling ticket-group dependence, but does not establish that Gradient Boosting is better than Random Forest. The synthetic data retained the real ticket structure and underestimated child survival (44-46% versus 57%), limiting how fully it represents the original data. See the [synthetic results](results/synth/) and [synthetic-data notebook](synthetic_copula.ipynb).

<p align="center"><img src="results/output.png" width="90%"></p>

**Figure 3:** Within-ticket survival concordance (ticket-weighted). Only G1, with a shared ticket latent, falls inside the real-data 95% interval.  

<p align="center"><img src="results/output2.png" width="90%"></p>

**Figure 4:** Change in log loss from adding companion features (P2 − P1-reg). Small markers: one per seed; large marker: mean over 20 seeds with 95% CI.

## What we learned and would do next

We learned that accuracy alone can hide problems: the Random Forest beat the sex-only reference on accuracy but had much worse log loss because it was overconfident. Companion features had to be built from training labels only, or they would leak the answer. Comparisons were only meaningful when both models used the same validation design. Building synthetic data showed us which structure a generator keeps and which it loses.

Some questions remain uncertain. The Random Forest vs Gradient Boosting difference comes from one 80/20 split and is too small to call. We have no Kaggle score for a separate Gradient Boosting submission. The synthetic-data results depend on the Gaussian copula's assumptions, which miss the child-survival effect.  

The Gaussian copula underestimated child survival (44–46% vs 57%). Its dependence is linear in the latent space, so it cannot represent a threshold effect like "children under 12 were prioritized," which also interacts with sex. Next, we would (1) add a derived variable that makes this relationship close to linear, such as a child indicator, before fitting the copula, or (2) fit separate copulas by subgroup (e.g., by sex and child status) and mix them. We would check whether the fix closes the child-survival gap without changing the within-Ticket results.  

## Reproduction, contributions, and sources

Setup and run instructions are in the repository [README](README.md).  

Jun Kim - Built the second pipeline, generated the synthetic data with a Gaussian copula, and updated parts of the README and the presentation slides (6 to 8).

Corbin Christiansen - Built initial pipeline and data cleaning/set up. Created automatic Kaggle submission. Helped with README and presentation slides (1 to 5).

Eli Barnes - Made the slide deck, submitted to Kaggle and recorded the scores, edited the README, and built the presentation slides (9 to the end).

*Data*
- Kaggle, *Titanic – Machine Learning from Disaster*. https://www.kaggle.com/competitions/titanic

*Methods*
- Sklar, A. (1959). Fonctions de répartition à n dimensions et leurs marges. *Publications de l'Institut de Statistique de l'Université de Paris*, 8, 229–231. (copulas)
