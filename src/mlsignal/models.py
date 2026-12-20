"""Two direction models: multinomial logistic regression, and a small PyTorch MLP.

Both see the same standardised features. The scaler is fit on the training rows only, then
applied to whatever rows are scored. Fitting the scaler on the scored rows would leak their
mean and variance into training.

The MLP is intentionally small: one hidden layer of 32 units, ReLU, and a 3-way output.
It is a check on whether a nonlinear model beats the linear baseline, not a search for the
best architecture.
"""

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn

SEED = 0
HIDDEN_UNITS = 32
# 40 full passes. On a three-blob check, 5 passes stayed near chance and 40 cleared 0.75.
EPOCHS = 40
BATCH_SIZE = 4096
LEARNING_RATE = 1e-3


@dataclass
class FittedModel:
    name: str
    scaler: StandardScaler
    predict_proba: object

    def probabilities(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba(self.scaler.transform(x))


def score(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """Accuracy and one-vs-rest macro AUC.

    AUC uses the predicted probabilities. A class that never appears in `y_true` makes AUC
    undefined; that did not happen on the pinned days, and the caller should not hide it if
    it does.
    """
    pred = proba.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "auc_ovr_macro": float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro")),
    }


def fit_logistic(x: np.ndarray, y: np.ndarray) -> FittedModel:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(x)
    model = LogisticRegression(max_iter=200, random_state=SEED)
    model.fit(scaled, y)
    return FittedModel("logistic", scaler, model.predict_proba)


class _MLP(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Linear(HIDDEN_UNITS, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def fit_mlp(x: np.ndarray, y: np.ndarray) -> FittedModel:
    torch.manual_seed(SEED)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(x).astype(np.float32)
    model = _MLP(scaled.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    features = torch.from_numpy(scaled)
    labels = torch.from_numpy(y)
    model.train()
    for _ in range(EPOCHS):
        order = torch.randperm(len(labels))
        for start in range(0, len(labels), BATCH_SIZE):
            batch = order[start : start + BATCH_SIZE]
            optimizer.zero_grad()
            loss = loss_fn(model(features[batch]), labels[batch])
            loss.backward()
            optimizer.step()
    model.eval()

    def predict_proba(x_scaled: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            logits = model(torch.from_numpy(x_scaled.astype(np.float32)))
            return torch.softmax(logits, dim=1).numpy()

    return FittedModel("mlp", scaler, predict_proba)
