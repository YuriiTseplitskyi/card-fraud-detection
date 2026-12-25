# Results on the competition data

Aggregates only. The paths in the `source` column belong to the team's private repository.

| File | What it holds |
|---|---|
| `final_model.json` | the final model on 395,381 labelled users |
| `family_ablation.csv` | the final model with one feature family removed |
| `feature_families.csv` | columns per family and their share of the mean absolute SHAP value |
| `experiments.csv` | 16 results out of 86 archived experiments |

- F1, precision, recall, PR-AUC and ROC-AUC of the final model and of the ablation are from the team's final report. For the final model, `card_fraud.model.evaluate` gives the same values on the saved out-of-fold scores.
- User counts, the confusion counts and `threshold_folds` were counted from the same scores.
- `f1_loss` is the final model minus the variant, both at their mean threshold, with a 95 % interval from 500 bootstrap samples of the users. It differs a little from the difference of the two nested F1 values.
- `f1_interval_95` is from 300 bootstrap samples of the users at the mean threshold.
- SHAP is from the team's run on 17,987 held-out users, 2,987 of them fraud. The shares add up the mean values per column.
- `population_features` are the columns counted over all users, labelled or not. `labelled_population_features` are counted over all labelled users, so they also cross the folds. `decline_reason_features` count decline reasons directly.
- `control_f1` is the result without the change in the same run, where the run recorded one. For 89 it is the recorded result of the final model. `blend` is XGBoost and LightGBM, `lightgbm x3` is the mean of three seeds.
