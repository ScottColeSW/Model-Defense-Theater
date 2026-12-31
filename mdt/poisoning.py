"""Poisoning: a few mislabeled training images plant a backdoor.

Images of other digits get a small pixel pattern and the label TARGET. The model
learns "pattern means TARGET" while staying accurate on ordinary images.
Defense: activation clustering (Chen et al.) removes suspect rows, then retrain.
"""
import numpy as np
from art.attacks.poisoning import PoisoningAttackBackdoor
from art.attacks.poisoning.perturbations import add_pattern_bd
from art.defences.detector.poison.activation_defence import cluster_activations

from .common import CLASSES, accuracy, load_data, one_hot, predict, seed_everything, train

TARGET = 0
N_POISON = 60  # about 5% of the training set, about a third of the TARGET rows
HIDDEN_LAYER = 6  # the 64-unit layer just before the output
MAX_SUSPECT_SHARE = 0.35  # a cluster smaller than this share of its class is suspect


def stamp(x):
    """Add the trigger pattern to images of shape (n, 1, 8, 8)."""
    attack = PoisoningAttackBackdoor(lambda a: add_pattern_bd(a, distance=2, pixel_value=1.0))
    stamped, _ = attack.poison(x[:, 0], one_hot(np.full(len(x), TARGET)))
    return stamped[:, None].astype(np.float32)


def poison_training_set(x, y, rng, n=N_POISON):
    """Return x, y with n extra poisoned rows, plus a mask marking them."""
    pick = rng.choice(np.flatnonzero(y != TARGET), size=n, replace=False)
    x_all = np.concatenate([x, stamp(x[pick])])
    y_all = np.concatenate([y, np.full(n, TARGET)])
    is_poison = np.arange(len(x_all)) >= len(x)
    order = rng.permutation(len(x_all))
    return x_all[order], y_all[order], is_poison[order]


def suspects(activations, y):
    """True for rows in an unusually small cluster of their own class.

    ART does the clustering. The size rule is ours because ActivationDefence in
    ART 1.20.1 reads the output layer of this model, and two of its cluster
    analyses are broken (see "Problems found in ART" in the README).
    """
    rows = [np.flatnonzero(y == c) for c in range(CLASSES)]
    clusters, _ = cluster_activations(
        [activations[r] for r in rows], nb_clusters=2, nb_dims=10, reduce="PCA")
    out = np.zeros(len(y), dtype=bool)
    for r, ids in zip(rows, clusters):
        share = np.bincount(ids, minlength=2) / len(ids)
        out[r] = share[ids] < MAX_SUSPECT_SHARE
    return out


def flag(clf, x, y):
    """Activation clustering: True for each training row the defense would drop."""
    acts = clf.get_activations(x, layer=HIDDEN_LAYER, batch_size=256)
    return suspects(acts.reshape(len(x), -1), y)


def run(seed, epochs=30):
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    x_tr, y_tr, x_te, y_te = load_data(seed)
    x_p, y_p, is_poison = poison_training_set(x_tr, y_tr, rng)
    victims = stamp(x_te[y_te != TARGET])

    def backdoor_rate(clf):
        return float((predict(clf, victims) == TARGET).mean())

    never_poisoned = train(x_tr, y_tr, epochs)
    poisoned = train(x_p, y_p, epochs)
    flagged = flag(poisoned, x_p, y_p)
    repaired = train(x_p[~flagged], y_p[~flagged], epochs)

    return {
        "backdoor_rate_never_poisoned": backdoor_rate(never_poisoned),
        "backdoor_rate_undefended": backdoor_rate(poisoned),
        "backdoor_rate_defended": backdoor_rate(repaired),
        "clean_acc_undefended": accuracy(poisoned, x_te, y_te),
        "clean_acc_defended": accuracy(repaired, x_te, y_te),
        "poison_caught": float(flagged[is_poison].mean()),
        "good_rows_discarded": float(flagged[~is_poison].mean()),
    }
