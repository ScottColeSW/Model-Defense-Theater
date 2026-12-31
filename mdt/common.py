"""Data, model and training shared by the three experiments.

The dataset is scikit-learn's bundled 8x8 handwritten digits (1,797 images), so
nothing is downloaded and every run fits on a CPU.
"""
import os
import random

import numpy as np
import torch
from art.estimators.classification import PyTorchClassifier
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

CLASSES = 10
DEVICE = os.environ.get("MDT_DEVICE", "cpu")  # cpu or cuda


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data(seed, test_size=0.3):
    """Return x_train, y_train, x_test, y_test: pixels in [0, 1], integer labels."""
    digits = load_digits()
    x = (digits.images / 16.0).astype(np.float32)[:, None, :, :]
    y = digits.target.astype(np.int64)
    x_tr, x_te, y_tr, y_te = train_test_split(
        x, y, test_size=test_size, stratify=y, random_state=seed)
    return x_tr, y_tr, x_te, y_te


def one_hot(y):
    return np.eye(CLASSES, dtype=np.float32)[y]


def make_net():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
        nn.Flatten(),
        nn.Linear(32 * 8 * 8, 64), nn.ReLU(),
        nn.Linear(64, CLASSES),
    )


def wrap(net, lr=1e-3):
    """Wrap a network as the ART classifier the attacks and defenses expect."""
    return PyTorchClassifier(
        model=net, loss=nn.CrossEntropyLoss(),
        optimizer=torch.optim.Adam(net.parameters(), lr=lr),
        input_shape=(1, 8, 8), nb_classes=CLASSES,
        clip_values=(0.0, 1.0), device_type="gpu" if DEVICE == "cuda" else "cpu")


def train(x, y, epochs=30, batch_size=64):
    clf = wrap(make_net())
    clf.fit(x, one_hot(y), batch_size=batch_size, nb_epochs=epochs, verbose=False)
    return clf


def predict(clf, x):
    return clf.predict(x).argmax(axis=1)


def accuracy(clf, x, y):
    return float((predict(clf, x) == y).mean())
