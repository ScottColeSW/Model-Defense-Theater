"""Evasion: PGD changes test images slightly so the model misreads them.

Defense: adversarial training (Madry et al.). The attack is run again, white-box,
against the defended model. Replaying the old images would flatter the defense.
"""
from art.attacks.evasion import ProjectedGradientDescent
from art.defences.trainer import AdversarialTrainerMadryPGD

from .common import accuracy, load_data, make_net, seed_everything, train, wrap

EPS = 0.15  # largest change to any pixel, on a 0 to 1 scale


def pgd(clf, x, y, eps=EPS, steps=50, restarts=3):
    attack = ProjectedGradientDescent(
        clf, eps=eps, eps_step=2.5 * eps / steps, max_iter=steps,
        num_random_init=restarts, batch_size=256, verbose=False)
    return attack.generate(x=x, y=y)


def run(seed, epochs=30, adv_epochs=60):
    seed_everything(seed)
    x_tr, y_tr, x_te, y_te = load_data(seed)

    plain = train(x_tr, y_tr, epochs)
    hardened = wrap(make_net())
    AdversarialTrainerMadryPGD(
        hardened, nb_epochs=adv_epochs, batch_size=64, eps=EPS, eps_step=EPS / 4,
        max_iter=7, num_random_init=1).fit(x_tr, y_tr)

    def attacked(clf, eps=EPS):
        return accuracy(clf, pgd(clf, x_te, y_te, eps), y_te)

    return {
        "clean_acc_undefended": accuracy(plain, x_te, y_te),
        "clean_acc_defended": accuracy(hardened, x_te, y_te),
        "attacked_acc_undefended": attacked(plain),
        "attacked_acc_defended": attacked(hardened),
        # Sanity check: with an unlimited budget the attack must win. If it does
        # not, the defense is hiding gradients and the number above is not real.
        "attacked_acc_defended_unlimited": attacked(hardened, eps=1.0),
    }
