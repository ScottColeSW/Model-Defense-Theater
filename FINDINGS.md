# Findings report: digit classifier

Assessment date: 2026-12-31. Target: a small PyTorch image classifier trained for this exercise. Every figure comes from a file in [`results/`](results/), and the [predictions](PREDICTIONS.md) were committed before each recorded run.

## Summary

With no defenses, the model failed all three tests. An attacker could make it misread about 9 in 10 images, plant a hidden trigger by corrupting 5% of its training data, and tell who was in the training set far better than by guessing.

Two of the three problems have a fix that held up under stronger attacks. **Poisoning does not**: both defenses tested were beaten, one of them simply by poisoning more rows.

| # | Finding | Severity | Best defense tested | Residual risk |
| --- | --- | --- | --- | --- |
| 1 | Training data can carry a backdoor | **High** | Neighbor label check | **Open.** Fails once about 5% of rows are poisoned |
| 2 | Small pixel changes defeat the model | **High** | Adversarial training | Reduced. About 1 image in 4 can still be flipped |
| 3 | Training records can be identified | **Medium** | Early stopping, or DP-SGD for a formal guarantee | Low, at a choice of cost |

Severity is a judgment for a model whose inputs or training data an outsider can reach. It depends on use, and should be reset for a real system.

## Finding 1: a backdoor through training data

**What an attacker needs:** the ability to add mislabeled rows to the training set.

**What happens:** the model behaves normally until it sees a small pixel pattern, then answers "0". Normal accuracy stays at 97%, so ordinary testing does not notice.

Share of triggered images that work (mean of ten seeds, lower is better):

| Poisoned rows added | No defense | Activation clustering | Neighbor label check |
| --- | --- | --- | --- |
| 20 (1.6%) | 82% | 65% | **3%** |
| 60 (4.6%) | 97% | 76% | 42% |
| 120 (8.7%) | 99% | 82% | 90% |

- Activation clustering failed at every level and discarded about 10% of good rows.
- The neighbor check compares each label with the most similar images. It uses no trained model, so a poisoned one cannot mislead it, and it discarded only 2% of good rows. It breaks when poisoned rows are numerous enough to vouch for each other.
- A subtler attack that kept labels correct did not work (1%), so it says nothing about either defense.

**Recommendation:** control who can add training data, record where each row came from, and cap how much any one source contributes. Use the neighbor check as a cheap extra filter, not as the control. Do not rely on activation clustering here.

## Finding 2: small changes defeat the model

**What an attacker needs:** the ability to submit images. The black-box version needs only the model's scores.

Accuracy under attack (mean of five seeds, higher is better):

| Attack | Toolkit | No defense | Adversarially trained |
| --- | --- | --- | --- |
| No attack | | 97% | 99% |
| PGD | ART | 11% | 77% |
| PGD, four times the steps | Foolbox | 11% | 77% |
| Auto-PGD, two loss functions | ART | 11%, 11% | 77%, 78% |
| Square, black-box | ART | 23% | 81% |
| Images built against the other model | ART | 70% | 90% |
| **Worst case: beaten by any one of the six** | | **9%** | **76%** |

Two independent toolkits agree to within a point, and combining all six attacks costs the defense only 1.4 points more than PGD alone. Round one also confirmed that an unlimited attack takes the defended model to 0%, so the defense is not merely hiding gradients.

**Recommendation:** use adversarial training. It had no accuracy cost here. For decisions that matter, add a second check, because about 1 in 4 images can still be flipped, and only changes up to 0.15 per pixel were tested.

## Finding 3: training records can be identified

**What an attacker needs:** the model's scores on a record, the record's label, and similar data to train comparison models.

Three data splits, 64 models attacked in each condition. AUC of 0.5 is a coin flip.

| Defense | Strongest attack (LiRA), AUC | Members caught at 1% false alarms | Normal accuracy |
| --- | --- | --- | --- |
| None | 0.82 | 23% | 82% |
| Early stopping (8 epochs) | 0.60 | 3.4% | **92%** |
| DP-SGD, epsilon 8 | **0.53** | 1.3% | 77% |

- The stronger attack raised AUC from round one's 0.73 to 0.82. DP-SGD still held.
- Early stopping missed the 0.55 bar but removed most of the leak and *improved* accuracy by 9 points, because the undefended model was badly overfitted.

**Recommendation:** stop overfitting first, since it is free. Add DP-SGD when the data is sensitive enough to need a provable limit and the accuracy cost is acceptable.

This model was made leaky on purpose (20% of its training labels are random), so a typical model would leak less.

## Limits

One small dataset, one small network, one assessor. Seeds reuse the same 1,797 images, so they show stability and not generality. Settings were chosen on separate development seeds. The adaptive attacks are standard ones; nobody outside the project has tried to break these defenses.

For speed, round two's DP-SGD models use a batched trainer in this repository. Tests check its gradients and noise against Opacus. Round one used Opacus directly.
