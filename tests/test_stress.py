"""Controls for round two: each new attack or defense must behave on cases with known answers."""
import numpy as np
import torch

from mdt import evasion, inference, poisoning, shadow, stress
from mdt.common import CLASSES, accuracy, load_data, seed_everything, train


def test_foolbox_attack_respects_the_budget_and_works():
    seed_everything(100)
    x_tr, y_tr, x_te, y_te = load_data(100)
    clf = train(x_tr, y_tr, epochs=15)
    x, y = x_te[:100], y_te[:100]
    adv = stress.foolbox_pgd(clf, x, y, steps=20, restarts=1)
    assert np.abs(adv - x).max() <= evasion.EPS + 1e-5
    assert accuracy(clf, adv, y) < accuracy(clf, x, y) - 0.3


def test_clean_label_poison_never_changes_a_label():
    x, y, _, _ = load_data(100)
    x_p, y_p, bad = stress.poison_clean_label(x, y, np.random.default_rng(0), 30)
    assert (y_p == y).all() and bad.sum() == 30 and (y[bad] == poisoning.TARGET).all()
    assert (x_p[~bad] == x[~bad]).all() and (x_p[bad] != x[bad]).any()


def test_neighbor_check_finds_wrong_labels_and_spares_right_ones():
    x, y, _, _ = load_data(100)
    wrong = np.arange(0, len(y), 25)
    y_bad = y.copy()
    y_bad[wrong] = (y[wrong] + 1) % CLASSES
    got = stress.label_disagrees(x, y_bad)
    mask = np.zeros(len(y), dtype=bool)
    mask[wrong] = True
    assert got[mask].mean() > 0.9 and got[~mask].mean() < 0.05


def _fake_logits(member, gap):
    """Outputs where members get `gap` extra confidence in label 0."""
    z = np.random.default_rng(0).normal(0, 1, (*member.shape, CLASSES))
    z[..., 0] += gap * member
    return torch.tensor(z), torch.zeros(member.shape[1], dtype=torch.long)


def test_lira_finds_a_planted_signal_and_nothing_when_there_is_none():
    member = np.random.default_rng(1).random((32, 400)) < 0.5
    strong = stress.attack_scores(*_fake_logits(member, 4.0), member)
    none = stress.attack_scores(*_fake_logits(member, 0.0), member)
    assert strong["lira_auc"] > 0.95
    assert abs(none["lira_auc"] - 0.5) < 0.03
    assert none["lira_tpr_at_1pct_fpr"] < 0.03


def test_confidence_is_the_log_odds_of_the_given_label():
    z = torch.log(torch.tensor([[[0.7, 0.2, 0.1]]], dtype=torch.double))
    got = stress.confidence(z, torch.tensor([0]))
    assert np.allclose(got, np.log(0.7 / 0.3))


def test_models_trained_together_learn_only_their_own_rows():
    """With random labels, a model can only score well on rows it was given."""
    seed_everything(100)
    x, y, _, _ = load_data(100)
    y = np.random.default_rng(0).integers(0, CLASSES, len(y))
    rows = torch.tensor(np.stack([np.arange(0, 120), np.arange(120, 240)]))
    params, base = shadow.train_many(torch.tensor(x), torch.tensor(y), rows, epochs=150)
    right = (shadow.logits_many(params, base, torch.tensor(x)).argmax(-1).numpy() == y)
    assert right[0, :120].mean() > 0.9 and right[1, 120:240].mean() > 0.9
    assert right[0, 120:240].mean() < 0.3 and right[1, :120].mean() < 0.3


def test_private_gradients_match_opacus():
    """Same weights, same records, noise off: our clipped sum must equal Opacus' own."""
    from opacus import GradSampleModule
    from opacus.optimizers import DPOptimizer

    from mdt.common import DEVICE, make_net
    seed_everything(100)
    x, y, _, _ = load_data(100)
    # Standard memory layout on purpose: Opacus 1.6.0 returns all-zero convolution
    # gradients for channels_last input (see "Problems found in Opacus" in the README).
    x = torch.tensor(x[:16]).clone(memory_format=torch.contiguous_format).to(DEVICE)
    y = torch.tensor(y[:16]).to(DEVICE)
    net = make_net().to(DEVICE)
    params = {n: p.detach().clone()[None] for n, p in net.named_parameters()}
    keep = torch.tensor([[1.0] * 12 + [0.0] * 4], device=DEVICE)  # the last 4 are padding
    ours = shadow._private_grads(make_net().to("meta"), params, x[None], y[None], keep, noise=0.0)

    wrapped = GradSampleModule(net)
    opt = DPOptimizer(torch.optim.SGD(net.parameters(), lr=0.0), noise_multiplier=0.0,
                      max_grad_norm=1.0, expected_batch_size=1)
    torch.nn.functional.cross_entropy(wrapped(x[:12]), y[:12]).backward()
    opt.pre_step()
    for name, p in net.named_parameters():
        assert torch.allclose(ours[name][0], p.grad, atol=1e-6), name


def test_private_noise_has_the_right_size():
    from mdt.common import DEVICE, make_net
    params = {n: p.detach()[None].to(DEVICE) for n, p in make_net().named_parameters()}
    x, y = torch.zeros(1, 4, 1, 8, 8, device=DEVICE), torch.zeros(1, 4, dtype=torch.long, device=DEVICE)
    nobody = torch.zeros(1, 4, device=DEVICE)  # no records drawn, so only noise remains
    got = shadow._private_grads(make_net().to("meta"), params, x, y, nobody, noise=1.7)
    assert abs(torch.cat([v.flatten() for v in got.values()]).std().item() - 1.7) < 0.02


def test_round_one_private_training_is_not_hit_by_the_opacus_layout_bug():
    """The data loader hands Opacus standard-layout batches, so convolution gradients are real."""
    from opacus import PrivacyEngine
    from torch.utils.data import DataLoader, TensorDataset

    from mdt.common import make_net
    x, y, _, _ = load_data(100)
    net = make_net()
    model, _, loader = PrivacyEngine().make_private(
        module=net, optimizer=torch.optim.SGD(net.parameters(), lr=0.0), noise_multiplier=1.0,
        data_loader=DataLoader(TensorDataset(torch.tensor(x[:200]), torch.tensor(y[:200])), batch_size=50),
        max_grad_norm=1.0)
    xb, yb = next(iter(loader))
    torch.nn.functional.cross_entropy(model(xb), yb).backward()
    assert (net[2].weight.grad_sample != 0).any()
