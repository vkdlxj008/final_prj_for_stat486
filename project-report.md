# Project Report: Titanic_Survival_Prediction

**Team:** Corbin Christiansen, Jun Kim, Eli Barnes  
**Route:** B: Kaggle  
**Repository:** [[Link to your repository README]](https://github.com/vkdlxj008/final_prj_for_stat486/blob/main/README.md)

Replace the prompts with your team's account of the project. Use paragraphs, figures, tables, and links where they help. You may rename or combine sections. The report should be long enough to fully describe your work; there is no page or word limit.

## Why we chose this project

[What question interested your team? Why did it matter to you? What did you hope to learn or accomplish?]

We chose this project because we wanted to get a more in depth experience of the ML pipeline. The Kaggle competition allowed us to take a problem from stat to finish and gave us freedom to make the decisions on how we were going to model the data. The Titanic dataset was a great choice because it was simple enough that it allowed us to focus on the ML aspects, but still give us a challenge.

## What we planned and what we did

[Describe the main steps of the project in an order a reader can follow. What data did you obtain or create? What ML method or pipeline did you build and try? Explain the important choices and link to the relevant code, dataset documentation, or figures. For route A, describe the team-designed component; for B, describe both pipelines, the design change and its reason, and which submission each produced; for C, describe the dataset construction and quality checks.]

## Challenges and decisions along the way

[Describe the most important difficulties, surprises, or tradeoffs. What did you try in response? Did the question, scope, data, or method change? Explain why and what you learned from attempts that did not work.]

## Final outcomes

Repeated stratified 5-fold cross-validation (five repeats; 25 folds) gave the passenger-feature Random Forest **81.2% accuracy** (SD 3.1 percentage points), compared with **78.7%** (SD 2.9) for the sex-only reference; the Random Forest won 20 of 25 folds. Its log loss was worse (**0.801** versus **0.517**, where lower is better), and its 98.4% training accuracy indicates overfitting and overconfident probabilities. The earlier Pipeline 1 Kaggle submission scored **0.78708**. In a separate 80/20 notebook split using ticket-based companion features, Random Forest reached **84.36%** held-out accuracy versus **83.80%** for Gradient Boosting; the 0.56-point difference on one split is too small to establish a reliable winner. Gradient Boosting had a smaller train-to-test gap (7.91 versus 13.95 points). There is no verified Kaggle score for a distinct Gradient Boosting submission, so the models cannot be compared on Kaggle. See the [run log](results/runs.csv), [fold scores](results/fold_scores/), and [baseline notebook](project_baseline.ipynb).

The supporting Gaussian-copula study found that adding leakage-safe same-ticket companion outcomes to a regularized Random Forest reduced real-data log loss by **0.0162** in all 20 runs, with a 0.3-point accuracy increase. A synthetic generator with a shared ticket-level latent (G1) reproduced the real within-ticket survival concordance (0.714 versus 0.688) and log-loss gain (-0.0157 versus -0.0162); the independent-within-ticket generator (G0) did not (concordance 0.577; log-loss change +0.0014, better in 7 of 20 runs). This supports the value of modeling ticket-group dependence, but does not establish that Gradient Boosting is better than Random Forest. The synthetic data retained the real ticket structure and underestimated child survival (44-46% versus 57%), limiting how fully it represents the original data. See the [synthetic results](results/synth/) and [synthetic-data notebook](synthetic_copula.ipynb).
## What we learned and would do next

[What did this project teach your team about the topic, the data, or ML practice? If you had more time, what would you investigate or improve next?]

Creating synthetic data and how it can help us model and visualize data.

## Reproduction, contributions, and sources

[Point readers to the repository README's setup and run instructions. Briefly describe each teammate's contributions. Credit datasets, code, papers, pretrained models, and material AI assistance that shaped the project.]

Jun Kim - build the second pipeline, generate the synthetic data through Gaussian Copula. update some Readme and presentation (6 to 8)

Corbin Christiansen - Built initial pipeline and data cleaning/set up. Created automatic Kaggle submitiion. Helped with README and presentation slides (1 to 5)
