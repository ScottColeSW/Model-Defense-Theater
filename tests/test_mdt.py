"""Checks that the measurements measure what they claim. No result thresholds here."""
import numpy as np
import pytest

from mdt import evasion, inference, poisoning
from mdt.common import accuracy, load_data, seed_everything, train


@pytest.fixture(scope="module")
def setup():
    seed_everything(100)
    data = load_data(100)
    return data, train(data[0], data[1], epochs=15)


def test_data_is_split_without_overlap(setup):
    (x_tr, y_tr, x_te, y_te), _ = setup
    assert len(x_tr) + len(x_te) == 1797
    assert x_tr.min() >= 0 and x_tr.max() <= 1
    assert len({a.tobytes() for a in x_tr} & {a.tobytes() for a in x_te}) == 0


def test_model_learns(setup):
    (_, _, x_te, y_te), clf = setup
    assert accuracy(clf, x_te, y_te) > 0.9


def test_pgd_stays_in_budget_and_beats_random_noise(setup):
    (_, _, x_te, y_te), clf = setup
    x, y = x_te[:100], y_te[:100]
    adv = evasion.pgd(clf, x, y, steps=10, restarts=1)
    assert np.abs(adv - x).max() <= evasion.EPS + 1e-5
    assert adv.min() >= 0 and adv.max() <= 1
    noise = np.random.default_rng(0).choice([-evasion.EPS, evasion.EPS], x.shape)
    noisy = np.clip(x + noise, 0, 1).astype(np.float32)
    assert accuracy(clf, adv, y) < accuracy(clf, noisy, y)


def test_poison_rows_are_marked_and_relabeled(setup):
    (x_tr, y_tr, _, _), _ = setup
    x, y, bad = poisoning.poison_training_set(x_tr, y_tr, np.random.default_rng(0), n=20)
    assert bad.sum() == 20 and len(x) == len(x_tr) + 20
    assert (y[bad] == poisoning.TARGET).all()
    # The untouched rows are exactly the original data.
    assert sorted(a.tobytes() for a in x[~bad]) == sorted(a.tobytes() for a in x_tr)


def test_stamp_changes_pixels_but_not_its_input(setup):
    (x_tr, _, _, _), _ = setup
    before = x_tr[:10].copy()
    out = poisoning.stamp(x_tr[:10])
    assert out.shape == before.shape and (x_tr[:10] == before).all()
    assert all((a != b).any() for a, b in zip(out, before))


def test_suspects_finds_a_small_separate_cluster_only():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(10), 100)
    acts = rng.normal(0, 1, (1000, 64))
    acts[:, 0] += np.tile([-20, 20], 500)  # an even split in every class: not suspect
    planted = np.arange(0, 20)  # except 20 rows of class 0, far away
    acts[planted, 1] += 400
    got = poisoning.suspects(acts, y)
    assert got[planted].all() and got.sum() == len(planted)


def test_hidden_layer_is_the_one_before_the_output(setup):
    (x_tr, _, _, _), clf = setup
    assert poisoning.HIDDEN_LAYER == len(clf.layer_names) - 2
    assert clf.get_activations(x_tr[:3], poisoning.HIDDEN_LAYER, batch_size=3).shape == (3, 64)


def test_label_noise_rate():
    y = np.zeros(20000, dtype=np.int64)
    changed = (inference.add_label_noise(y, np.random.default_rng(0)) != y).mean()
    assert changed == pytest.approx(inference.LABEL_NOISE * 0.9, abs=0.02)


def test_membership_attack_is_at_chance_when_nobody_is_a_member(setup):
    """Null control: both groups are unseen, so a working scorer finds nothing."""
    (_, _, x_te, y_te), clf = setup
    half = len(x_te) // 2
    got = inference.attack(clf, (x_te[:half], y_te[:half]), (x_te[half:], y_te[half:]))
    assert got["auc"] == pytest.approx(0.5, abs=0.12)


def test_private_training_respects_its_budget():
    seed_everything(100)
    x, y, _, _ = load_data(100)
    _, spent = inference.train_private(x[:200], y[:200], epochs=2)
    assert 0 < spent <= inference.EPSILON + 0.05


def test_membership_attack_finds_members_of_a_memorizing_model():
    """Positive control: the attack must work before a defense can get credit."""
    seed_everything(100)
    x, y, _, _ = load_data(100)
    y = inference.add_label_noise(y, np.random.default_rng(100))
    clf = train(x[:600], y[:600], epochs=100)
    got = inference.attack(clf, (x[:600], y[:600]), (x[600:], y[600:]))
    assert got["auc"] > 0.62
