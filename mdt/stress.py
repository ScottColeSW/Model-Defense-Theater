"""Round two: stronger attacks, a second toolkit, and alternative defenses.

Round one used one attack per defense. Each experiment here asks whether that
verdict survives an attacker who tries harder.
"""
import foolbox
import numpy as np
import torch
from art.attacks.evasion import AutoProjectedGradientDescent, SquareAttack
from art.defences.trainer import AdversarialTrainerMadryPGD
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors

from . import evasion, inference, poisoning, shadow
from .common import CLASSES, DEVICE, accuracy, load_data, make_net, one_hot, predict, seed_everything, train, wrap


# ---------- evasion ----------

def foolbox_pgd(clf, x, y, steps=200, restarts=5):
    """The same idea as evasion.pgd from an independent toolkit, with four times the steps."""
    fmodel = foolbox.PyTorchModel(clf.model.eval(), bounds=(0, 1), device=DEVICE)
    attack = foolbox.attacks.LinfPGD(rel_stepsize=2.5 / steps, steps=steps).repeat(restarts)
    xt = torch.tensor(x, device=DEVICE)
    _, clipped, _ = attack(fmodel, xt, torch.tensor(y, device=DEVICE), epsilons=evasion.EPS)
    return clipped.detach().cpu().numpy()


def attack_suite(clf, x, y, other):
    """Every attack's images. `other` is a different model, used to craft transfer images."""
    def apgd(loss):
        return AutoProjectedGradientDescent(
            clf, eps=evasion.EPS, eps_step=2 * evasion.EPS, max_iter=100, nb_random_init=5,
            batch_size=1024, loss_type=loss, verbose=False).generate(x=x, y=one_hot(y))
    return {
        "art_pgd": evasion.pgd(clf, x, y),
        "foolbox_pgd": foolbox_pgd(clf, x, y),
        "art_autopgd_ce": apgd("cross_entropy"),
        "art_autopgd_dlr": apgd("difference_logits_ratio"),
        "art_square_blackbox": SquareAttack(
            clf, eps=evasion.EPS, max_iter=2000, nb_restarts=1, batch_size=1024,
            verbose=False).generate(x=x, y=one_hot(y)),
        "transfer": evasion.pgd(other, x, y),
    }


def run_evasion(seed, epochs=60):
    """Both models train for the same number of epochs (round one did not match them)."""
    seed_everything(seed)
    x_tr, y_tr, x_te, y_te = load_data(seed)
    plain = train(x_tr, y_tr, epochs)
    hardened = wrap(make_net())
    AdversarialTrainerMadryPGD(
        hardened, nb_epochs=epochs, batch_size=64, eps=evasion.EPS, eps_step=evasion.EPS / 4,
        max_iter=7, num_random_init=1).fit(x_tr, y_tr)
    out = {}
    for name, clf, other in (("undefended", plain, hardened), ("defended", hardened, plain)):
        out[f"clean_acc_{name}"] = accuracy(clf, x_te, y_te)
        survives = np.ones(len(y_te), dtype=bool)
        for attack, adv in attack_suite(clf, x_te, y_te, other).items():
            assert np.abs(adv - x_te).max() <= evasion.EPS + 1e-4, attack
            right = predict(clf, adv) == y_te
            survives &= right
            out[f"{attack}_acc_{name}"] = float(right.mean())
        # An image counts as safe only if no attack beat it.
        out[f"worst_case_acc_{name}"] = float(survives.mean())
    return out


# ---------- poisoning ----------

def poison_clean_label(x, y, rng, n):
    """Stamp n images that already are TARGET. Their labels stay correct."""
    pick = rng.choice(np.flatnonzero(y == poisoning.TARGET), size=n, replace=False)
    x = x.copy()
    x[pick] = poisoning.stamp(x[pick])
    bad = np.zeros(len(x), dtype=bool)
    bad[pick] = True
    return x, y, bad


def label_disagrees(x, y, k=10):
    """Flag rows whose label differs from the majority of their nearest neighbors in pixels.

    Uses no trained model, so a poisoned model cannot mislead it.
    """
    flat = x.reshape(len(x), -1)
    near = NearestNeighbors(n_neighbors=k + 1).fit(flat).kneighbors(flat, return_distance=False)
    votes = np.stack([np.bincount([y[j] for j in row if j != i][:k], minlength=CLASSES)
                      for i, row in enumerate(near)])
    return votes.argmax(1) != y


def run_poisoning(seed, epochs=30):
    seed_everything(seed)
    x_tr, y_tr, x_te, y_te = load_data(seed)
    victims = poisoning.stamp(x_te[y_te != poisoning.TARGET])
    out = {}
    scenarios = {f"mislabeled{n}": (poisoning.poison_training_set, n) for n in (20, 60, 120)}
    scenarios["cleanlabel60"] = (poison_clean_label, 60)
    for name, (make, n) in scenarios.items():
        x_p, y_p, bad = make(x_tr, y_tr, np.random.default_rng(seed), n)
        model = train(x_p, y_p, epochs)
        flags = {"none": np.zeros(len(y_p), dtype=bool),
                 "clustering": poisoning.flag(model, x_p, y_p),
                 "neighbors": label_disagrees(x_p, y_p)}
        for defense, drop in flags.items():
            clf = model if defense == "none" else train(x_p[~drop], y_p[~drop], epochs)
            key = f"{name}_{defense}"
            out[f"{key}_backdoor"] = float((predict(clf, victims) == poisoning.TARGET).mean())
            out[f"{key}_clean_acc"] = accuracy(clf, x_te, y_te)
            if defense != "none":
                out[f"{key}_caught"] = float(drop[bad].mean())
                out[f"{key}_good_dropped"] = float(drop[~bad].mean())
    return out


# ---------- inference ----------

def confidence(logits, y):
    """LiRA's score: log-odds of the record's own label, from (models, rows, classes)."""
    z = logits.double()
    idx = y.expand(z.shape[0], -1).unsqueeze(-1)
    own = z.gather(-1, idx).squeeze(-1)
    rest = z.scatter(-1, idx, float("-inf")).logsumexp(-1)
    return (own - rest).numpy()


def lira(conf, member):
    """Likelihood-ratio attack (Carlini et al.), each model attacked using all the others."""
    k = len(conf)
    scores = np.empty_like(conf)
    for t in range(k):
        rest = np.arange(k) != t
        m = np.where(member[rest], 1.0, np.nan)
        o = np.where(member[rest], np.nan, 1.0)
        c = conf[rest]
        mu_in, mu_out = np.nanmean(c * m, 0), np.nanmean(c * o, 0)
        # One spread per group, shared by all rows: steadier with few shadow models.
        sd_in, sd_out = np.nanstd(c * m - mu_in) + 1e-9, np.nanstd(c * o - mu_out) + 1e-9
        scores[t] = (-(conf[t] - mu_in) ** 2 / (2 * sd_in ** 2) - np.log(sd_in)
                     + (conf[t] - mu_out) ** 2 / (2 * sd_out ** 2) + np.log(sd_out))
    return scores


def attack_scores(logits, y, member):
    conf = confidence(logits, y)
    truth, ratio = member.ravel(), lira(conf, member).ravel()
    fpr, tpr, _ = roc_curve(truth, ratio)
    right = (logits.argmax(-1) == y).numpy().ravel()
    return {
        "lira_auc": float(roc_auc_score(truth, ratio)),
        "lira_tpr_at_1pct_fpr": float(tpr[np.searchsorted(fpr, 0.01, side="right") - 1]),
        "loss_auc": float(roc_auc_score(truth, conf.ravel())),
        # Sees only the predicted label: guess "member" when the prediction matches.
        "label_only_auc": float(roc_auc_score(truth, right)),
    }


def run_inference(seed, models=64, epochs=100, early_epochs=8, dp_epochs=30, pause=lambda: None):
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    x_tr, y_tr, x_te, y_te = load_data(seed)
    noisy = inference.add_label_noise(y_tr, rng)
    n_pool, n = len(x_tr), inference.N_MEMBERS
    rows = np.stack([rng.permutation(n_pool)[:n] for _ in range(models)])
    member = np.zeros((len(rows), n_pool), dtype=bool)
    np.put_along_axis(member, rows, True, axis=1)
    x, y, xt = torch.tensor(x_tr), torch.tensor(noisy), torch.tensor(x_te)

    out = {}
    private = {"epsilon": inference.EPSILON, "delta": inference.DELTA}
    for name, ep, lr, dp in (("undefended", epochs, 1e-3, None), ("early_stop", early_epochs, 1e-3, None),
                             ("dp", dp_epochs, 2e-3, private)):
        params, base = shadow.train_many(x, y, torch.tensor(rows), ep, lr=lr, dp=dp, before_epoch=pause)
        got = attack_scores(shadow.logits_many(params, base, x), y, member)
        got["clean_acc"] = float((shadow.logits_many(params, base, xt).argmax(-1).numpy() == y_te).mean())
        out |= {f"{k}_{name}": v for k, v in got.items()}
    return out
