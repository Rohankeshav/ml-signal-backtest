# M4 walkthrough: logistic regression and a small MLP

M4 trains two models and logs them in MLflow. The scores here are a development check.
The walk-forward score is M5.

## Split

- Train: 2024-01-01 through 2024-06-01, 518,147 labelled seconds
- Development day: 2024-07-01, 86,358 labelled seconds
- Days from August through December are not used in this milestone

The scaler is fit on the training rows only.

## Models

**Logistic regression.** `sklearn.linear_model.LogisticRegression`, multinomial, `max_iter=200`,
seed 0. This is the baseline: if a linear model cannot beat the class frequencies, a larger
network is unlikely to be the missing piece.

**MLP.** One hidden layer of 32 units, ReLU, 3 outputs, Adam, learning rate 0.001, batch size
4096, 40 epochs, seed 0. Forty epochs is a fixed budget, not a tuned optimum. On a synthetic
three-blob problem, 5 epochs stayed near chance.

Inputs are the 16 feature columns from M2. Quotes and label columns are excluded.

## Metrics

Accuracy, and macro one-vs-rest AUC from the predicted probabilities.

## Measured development scores

From `uv run mlsignal-train`:

| Model | Train accuracy | Train AUC | Dev accuracy | Dev AUC |
|---|---:|---:|---:|---:|
| Logistic | 0.5254937305436488 | 0.6744133108089909 | 0.5139072234187916 | 0.6730639188700032 |
| MLP | 0.5291239744705653 | 0.6859242309999312 | 0.5162694828504597 | 0.6798618449550293 |

On 2024-07-01 the largest class is down, 36,838 of 86,358 rows, so always predicting down
has accuracy 0.42657310266564763. Both models beat that on this development day. The MLP is
ahead of logistic regression by a small margin. Neither result is the walk-forward result.

MLflow stores the runs in `mlflow.db`, which is git-ignored. Each run records the dataset
version, the day lists, the feature list, and the seed.

## Run

```bash
uv run mlsignal-train
uv run pytest tests/test_models.py
```
