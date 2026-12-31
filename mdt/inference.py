"""Inference: guess whether a given record was in the training set.

The attacker sees the model's outputs and each record's label, and has known members
and non-members to learn from. Evaluation uses records the attacker never learned from.
Defense: DP-SGD (Opacus), which clips and noises each record's gradient.

The digits are easy enough that a normal model barely memorizes them. A share of
the labels is randomized, for members and non-members alike, so there is
something to memorize. This is a deliberately leaky setup, not a typical one.
"""
import warnings

import numpy as np
import torch
from art.attacks.inference.membership_inference import MembershipInferenceBlackBox
from opacus import PrivacyEngine
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .common import CLASSES, accuracy, load_data, make_net, one_hot, seed_everything, train, wrap

N_MEMBERS = 600
LABEL_NOISE = 0.2
EPSILON, DELTA = 8.0, 1e-3


def add_label_noise(y, rng, share=LABEL_NOISE):
    y = y.copy()
    hit = rng.random(len(y)) < share
    y[hit] = rng.integers(0, CLASSES, hit.sum())
    return y


def train_private(x, y, epochs=30, batch_size=64, lr=2e-3):
    """Train with DP-SGD. Returns the classifier and the epsilon actually spent."""
    net = make_net()
    loader = DataLoader(TensorDataset(torch.tensor(x), torch.tensor(y)), batch_size=batch_size)
    engine = PrivacyEngine()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Opacus notes on RNG and backward hooks
        private, opt, loader = engine.make_private_with_epsilon(
            module=net, optimizer=torch.optim.Adam(net.parameters(), lr=lr),
            data_loader=loader, target_epsilon=EPSILON, target_delta=DELTA,
            epochs=epochs, max_grad_norm=1.0)
        loss_fn = nn.CrossEntropyLoss()
        for _ in range(epochs):
            for xb, yb in loader:
                if len(xb) == 0:
                    continue
                opt.zero_grad()
                loss_fn(private(xb), yb).backward()
                opt.step()
        spent = engine.get_epsilon(DELTA)
    trained = make_net()
    trained.load_state_dict(private._module.state_dict())
    return wrap(trained), float(spent)


def attack(clf, members, non_members):
    """Learn on half of each group, score on the other half."""
    (xm, ym), (xn, yn) = members, non_members
    hm, hn = len(xm) // 2, len(xn) // 2
    # "loss" gives the attack the model's loss on the record's own label. From raw
    # scores it stays near chance here, which would flatter the defense.
    mia = MembershipInferenceBlackBox(clf, input_type="loss", attack_model_type="gb")
    mia.fit(xm[:hm], one_hot(ym[:hm]), xn[:hn], one_hot(yn[:hn]))

    def score(x, y):
        return np.asarray(mia.infer(x, one_hot(y), probabilities=True)).reshape(len(x))

    s_in, s_out = score(xm[hm:], ym[hm:]), score(xn[hn:], yn[hn:])
    truth = np.r_[np.ones(len(s_in)), np.zeros(len(s_out))]
    return {
        "auc": float(roc_auc_score(truth, np.r_[s_in, s_out])),
        "balanced_acc": float(((s_in > 0.5).mean() + (s_out <= 0.5).mean()) / 2),
    }


def run(seed, epochs=100, dp_epochs=30):
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    x_tr, y_tr, x_te, y_te = load_data(seed)
    noisy = add_label_noise(y_tr, rng)
    members = x_tr[:N_MEMBERS], noisy[:N_MEMBERS]
    outsiders = x_tr[N_MEMBERS:], noisy[N_MEMBERS:]

    plain = train(*members, epochs)
    private, spent = train_private(*members, epochs=dp_epochs)
    a, b = attack(plain, members, outsiders), attack(private, members, outsiders)

    return {
        "attack_auc_undefended": a["auc"],
        "attack_auc_defended": b["auc"],
        "attack_acc_undefended": a["balanced_acc"],
        "attack_acc_defended": b["balanced_acc"],
        "clean_acc_undefended": accuracy(plain, x_te, y_te),
        "clean_acc_defended": accuracy(private, x_te, y_te),
        "epsilon_spent": spent,
    }
