# Model Defense Theater

Three classic attacks on a machine learning model, each tested against a defense. Built with PyTorch and IBM's [Adversarial Robustness Toolbox](https://github.com/Trusted-AI/adversarial-robustness-toolbox) (ART).

**[Read the findings report](FINDINGS.md)** for what was found, how serious it is and what to do about it.

Every defense gets two scores: how much of the attack it stops, and what it costs in normal accuracy. This is the model-level companion to [Agent Defense Theater](https://github.com/ScottColeSW/Agent-Defense-Theater), which asks the same question about AI agents.

## Round one results

Means over five seeds, with the lowest and highest seed in parentheses. The [predictions](PREDICTIONS.md) were committed before this run.

| Attack | Measure | No defense | With defense | Normal accuracy, before and after | Verdict |
| --- | --- | --- | --- | --- | --- |
| **Evasion**: small pixel changes at test time (PGD) | Accuracy under attack, higher is better | 0.116 (0.061 to 0.163) | **0.766** (0.750 to 0.787) | 0.974, 0.986 | Adversarial training held, at no accuracy cost |
| **Poisoning**: 60 mislabeled training images plant a backdoor | Triggered images misread as "0", lower is better | 0.959 (0.928 to 0.992) | **0.583** (0.016 to 0.802) | 0.969, 0.940 | Activation clustering **failed** |
| **Inference**: guess who was in the training data | Attack AUC, 0.5 is a coin flip | 0.731 (0.701 to 0.781) | **0.492** (0.473 to 0.511) | 0.837, 0.793 | DP-SGD held, but cost too much accuracy |

What to take from it:

- **The poisoning defense worked on one seed out of five.** There it caught 98% of the poisoned rows and the backdoor vanished (0.016). On the other four it caught 35% to 63%, and 64% to 80% of triggers still worked. Anyone who tested one lucky seed would have called it solved. It also threw away about 10% of the good training rows.
- **Privacy had a price.** At a privacy budget of epsilon 8, the attacker did no better than guessing, and the model lost 4.4 points of accuracy. The bar allowed 3.
- **A weak attack makes any defense look good.** In development, ART's membership attack on raw model scores sat near chance (AUC about 0.53) against a model that had memorized its whole training set. Giving it the model's loss instead raised that to about 0.72. The tests now require the attack to work before a defense can get credit.

Against the predictions: every verdict landed as predicted. One size was off: the privacy cost was predicted at 0.05 to 0.10 and came in at 0.044.

## Round two: do the verdicts survive a stronger attacker?

| Defense | New pressure | Outcome |
| --- | --- | --- |
| Adversarial training | Six attacks, two toolkits (ART and Foolbox), one of them black-box | **Held**: 76% accuracy in the worst case |
| Activation clustering | Ten seeds, three amounts of poison | **Failed** at all three |
| Neighbor label check (new) | Same | Held at 20 poisoned rows (3%), **failed** at 60 and 120 (42%, 90%) |
| DP-SGD | LiRA, using 64 comparison models | **Held**: AUC 0.53 against 0.82 undefended |
| Early stopping (new) | Same | Missed the bar at 0.60, but raised accuracy from 82% to 92% |

Every round-two verdict landed as predicted.

## Run it

```
python -m venv .venv
.venv/Scripts/activate        # Windows; elsewhere: source .venv/bin/activate
pip install -e ".[test]"
python -m pytest              # about 25 seconds
python -m mdt all             # about 7 minutes on a CPU
python -m mdt poisoning       # or one at a time: evasion, poisoning, inference
python -m mdt stress          # round two, about 20 minutes on a GPU
```

No GPU needed for round one, and no dataset download. Set `MDT_DEVICE=cuda` to use an NVIDIA GPU (install a CUDA build of PyTorch first); runs pause above 72 C. The data is the set of 1,797 small handwritten digits that ships with scikit-learn. Add `--save` to write a result file; it refuses unless the git tree is clean, so each result names the exact code behind it.

Exact package versions are recorded in each file under `results/`.

## How each one is kept honest

| | Attack | Defense | Check |
| --- | --- | --- | --- |
| [evasion](mdt/evasion.py) | PGD, 50 steps, 3 restarts, at most 0.15 change per pixel | Adversarial training | The attack is rebuilt against the defended model, not replayed. With an unlimited budget it must win, and does (accuracy 0.000), so the defense is not just hiding gradients |
| [poisoning](mdt/poisoning.py) | A pixel pattern on images relabeled "0" | Cluster each class's activations, drop small clusters, retrain | A model that was never poisoned reacts to the pattern 0.2% of the time |
| [inference](mdt/inference.py) | ART's black-box membership attack on the model's loss | DP-SGD, from Opacus | Scored on records the attacker never learned from, and retrained against the defended model |

## What this does not show

- One small dataset and one small network. The numbers do not carry over to other models.
- Seeds reuse the same 1,797 images with different splits. They show stability, not generality.
- The settings were chosen on development seeds 100 to 103, so the predictions were informed ones.
- The inference model is leaky on purpose: 20% of its training labels are randomized, because the digits are too easy to memorize otherwise. A typical model would leak less.
- The adversarially trained model trained for more epochs (60 against 30), so its slightly higher normal accuracy should not be credited to the defense.
- Standard attacks, chosen by one author. An independent attacker could do better.

## Problems found in the tools

Checked on 2026-12-31 against the current releases and development branches.

**ART, `ActivationDefence`.** The poisoning defense uses ART's clustering with its own size rule (ART's default threshold, 35%) because of these:

1. `cluster_analysis="silhouette-scores"` lists the suspicious cluster as the clean one too, so good rows never get a verdict and keep whatever was in memory. With 10 obvious poison rows among 100, it discarded all 90 good ones. A user saw the symptom in 2019 ([issue 186](https://github.com/Trusted-AI/adversarial-robustness-toolbox/issues/186)); it was closed without a posted cause. The faulty line is in every release checked, from 0.10.0 to 1.20.1, and in the 1.21.0 branch.
2. `cluster_analysis="relative-size"` crashes with current NumPy. Fixed on ART's main branch, not yet released.
3. For a PyTorch `Sequential` model it reads the output layer, not the last hidden layer. Reported as [issue 1810](https://github.com/Trusted-AI/adversarial-robustness-toolbox/issues/1810) and closed; the code still selects the layer the same way.

**Opacus 1.6.0.** Per-record gradients for `Conv2d` are wrong, sometimes all zero, when images are in PyTorch's `channels_last` memory layout. There is no warning. In ghost clipping mode, one record's influence went over the limit by up to about 2% in the networks tried. A full-text search of issues, pull requests and comments found no existing report. To avoid it, call `x.contiguous()` before the model. Round one was not affected: its data loader produces the standard layout, and a test checks that.

*Correction: the first version of this page said no report of the ART silhouette problem existed. Issue 186 is one.*

## License

MIT
