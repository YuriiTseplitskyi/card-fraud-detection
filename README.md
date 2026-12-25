# Card fraud detection

Finds fraudulent users of an online service from their card payments: 569 features per user, three LightGBM models and a threshold chosen for F1. Made by a team of three for the semifinal of the SKELAR x mono AI Competition 2026, semifinal winner.

![Nested F1 grows from 0.605 to 0.733 over ten kept experiments](docs/progress.png)

The experiments that were kept, in order. They come from separate runs, so small steps between neighbours are not exact.

## Result

395,381 labelled users, 14,932 of them fraud (3.8 %).

| Nested F1 | Precision | Recall | PR-AUC | ROC-AUC |
|---|---|---|---|---|
| **0.7325** | 0.757 | 0.709 | 0.816 | 0.986 |

At the chosen threshold the model flags 13,983 users: 10,592 are fraud and 3,391 are not. It misses 4,340.

**Read this number with care.** Part of the features counts how many users share a card, a name or a country. These counts use no labels, but they were made over all users at once, including the ones being scored and the unlabelled test users. That was possible in the competition, where all payments were given. A live system sees only the past, so its F1 would probably be lower. Nobody measured by how much. See [Leakage analysis](#leakage-analysis).

What one feature family is worth, when the same model is trained without it:

| Model | Features | Nested F1 | Precision | Recall | F1 lost, 95 % interval |
|---|---|---|---|---|---|
| all features | 569 | 0.7325 | 0.757 | 0.709 | |
| without e-mail features | 503 | 0.7153 | 0.752 | 0.684 | 0.0127 to 0.0195 |
| without graph features | 552 | 0.7254 | 0.736 | 0.715 | 0.0047 to 0.0101 |
| without anomaly features | 567 | 0.7304 | 0.754 | 0.710 | -0.0005 to 0.0038 |

The gain from the anomaly features is within the noise.

Some of the 86 archived experiments, with the control from the same run. The control is the model without the change. For 89 it is the recorded result of the final model.

| No. | Change | Nested F1 | Control | Kept |
|---|---|---|---|---|
| 21 | SVD embedding of shared holder names | 0.6503 | 0.6356 | yes |
| 59 | weekly volatility of cards and names | 0.7024 | 0.6939 | yes |
| 62 | volatility of mismatched payments only | 0.7106 | 0.7023 | yes |
| 64 | 62 plus holder-name content | 0.7176 | 0.7030 | yes |
| 71 | e-mail alias patterns of holder names | 0.7269 | 0.7194 | yes |
| 82 | supervised graph neural network score | 0.7078 | 0.7153 | no |
| 84 | unsupervised graph network embeddings | 0.7147 | 0.7153 | no |
| 89 | feature pruning by null importance | 0.7299 | 0.7326 | no |

All numbers are in [`results/`](results/README.md), with the source of each.

## How it works

```mermaid
flowchart LR
    A[users and payments] --> B[10 feature families]
    B --> C[5 folds of users]
    C --> D[LightGBM, 3 seeds, mean score]
    D --> E[threshold on 4 parts, F1 on the 5th]
```

| Family | Columns | Why it helps |
|---|---|---|
| behaviour | 90 | stolen cards are tried in series: declines, retries, many cards and names |
| e-mail | 66 | an owner's name often fits the e-mail handle (`jsmith`, `johns`), a stolen one does not |
| holder content | 21 | odd names on the card: placeholders, digits, many different names |
| graph | 17 | fraudulent accounts share cards and holder names |
| frequency | 40 | how common or rare the card, name, country and currency are |
| entity volatility | 120 | a card or name that suddenly gets many users or declines in a week |
| identity volatility | 130 | the same, only for payments where name and e-mail do not fit |
| recurring | 55 | a clean first payment that hides later recurring charges |
| lifecycle | 28 | fraud starts soon after the registration |
| anomaly | 2 | how unusual the identity columns are, from a robust covariance model without labels |

Validation:

1. Users are split into 5 stratified folds. A row is a user, so nobody is in two folds.
2. Each user is scored by three models that never saw this user.
3. The scores are split into 5 parts again. The threshold is chosen on four parts and F1 is measured on the fifth. The mean of the five is the nested F1: 0.749, 0.721, 0.741, 0.725, 0.727.

Only the threshold is nested. The model parameters and the feature families were chosen on the same users over the 86 experiments, and there was no untouched hold-out set, so 0.7325 is somewhat optimistic.

## Leakage analysis

| Question | Finding |
|---|---|
| Do labels leak into the features? | No direct leak was found in the team's audit. Here a test flips all labels and checks that no feature changes. |
| Do features see the scored users? | Yes. 196 columns are counted over all 564,830 users, labelled or not, and carry 25 % of the mean absolute SHAP value. 120 more are counted over all labelled users (3 %). |
| Is the split like real use? | No. Folds are random. Payments of one card can be in two folds, and the model sees a user's whole history. A split by time or by country was written but has no recorded result. |
| Does the model only repeat the existing antifraud system? | Partly. 16 columns count decline reasons, "fraud" and "antifraud" among them, and carry 13 % of the mean absolute SHAP value. The score does not say how early fraud is found. |
| Does the threshold inflate F1? | Hardly. F1 with one threshold fitted on everyone is 0.7331, nested 0.7325. |

The team's audit was made on experiment 64 (F1 0.718), not on the final model. The later columns, e-mail aliases and anomaly rank, were checked for this repository by reading and by tests.

## Structure

```
card_fraud/
  tables.py        loading and cleaning of the input tables
  behaviour.py     amounts, declines, retries, mismatches
  lifecycle.py     timing of the events
  recurring.py     clean start, then recurring charges
  identity.py      holder name against e-mail handle
  population.py    shared cards, frequencies, holder embedding
  volatility.py    weekly history of cards and names
  anomaly.py       label-free anomaly rank, fitted per fold
  frame.py         joins the families
  model.py         LightGBM, out-of-fold scores, nested threshold
  synthetic.py     generator of made-up users and payments
  plot.py          the plot above
results/           aggregate results on the competition data
tests/             offline tests
```

## Run

Python 3.12.

```bash
git clone https://github.com/YuriiTseplitskyi/card-fraud-detection.git
cd card-fraud-detection
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The demo makes up 4,000 users, builds the features, runs the nested validation and prints the metrics (under a minute):

```bash
python -m card_fraud demo
```

**The demo score is on made-up data and says nothing about the real result.** The fraud pattern in it was written by hand. The demo also uses 100 trees per model in place of 1,400.

The same with the family ablation, then the final settings on a folder with your own tables:

```bash
python -m card_fraud demo --ablation --out out/demo.json
python -m card_fraud run data/made_up
```

The folder needs `train_users.csv` and `train_transactions.csv`, and can have `test_users.csv` and `test_transactions.csv`. The columns are listed in `card_fraud/tables.py`.

## Test

```bash
pip install -r requirements-dev.txt
ruff check . && pytest
```

## Data

The competition data is not in this repository, not even in part: no rows, ids, labels, scores or models. `results/` holds aggregates only. All rows in the demo and in the tests are made up by a seeded generator.

## My part

Counted from the commits: I added 27 of the 86 experiment folders, my teammates 59. Of my 14 commits (28 in total) one brought most of these folders, so the commits show who added an experiment, not who ran it.

- Mine: holder-name content (39) and its union with the volatility features (64), e-mail alias patterns (71), the anomaly rank (75), the bag of three seeds (81, 82), the family ablation that gave the final model (83b), the leakage audit (70), the comparison of the last two candidates (90) and the final model package (91).
- Teammates: the first pipeline with behaviour and card-sharing features, frequency and lifecycle features, recurring features, the holder embedding, the first e-mail features, both volatility families, the parameter search and the graph neural networks.

## Limits

- The real numbers cannot be reproduced without the competition data. The code here has not been run on it.
- The code is a cleaned and shortened version of the team's code. On made-up data it was compared with the original: 555 of 559 columns are equal. The registration day has another zero point, the two anomaly columns depend on the scikit-learn version (equal to 0.001 with the same version), and the last one is a repaired bug.
- That bug: the time to the second payment was almost always zero in the final model. Ten more of its 569 columns were always zero after a faulty join and are left out here. So a new run on the real data would not give exactly the same score.
- Pruning by null importance (experiment 86) reached 0.7352 in its own run and 0.7305 when it was repeated on the folds of the final model. The reason was not found, so differences of a few thousandths between runs should not be trusted.
- The 95 % interval of the final F1 from resampling users is 0.728 to 0.738. It does not cover the choices made on the same users.

## License

No licence is granted yet: this is team work, and all authors have to agree on one.
