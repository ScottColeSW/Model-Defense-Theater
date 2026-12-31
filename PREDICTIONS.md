# Predictions

Written 2026-12-31 and committed before the recorded run on seeds 0 to 4.

These are not blind guesses. The attacks, defenses and settings were chosen during
development on seeds 100 to 103, and those runs inform the numbers below. Seeds 0 to
4 use the same dataset with different splits and initializations, so this run checks
that the result holds across seeds. It does not check that it holds on other data.

Every bar is judged on the mean over five seeds.

| Experiment | Attack works (required, else the defense is untested) | Defense holds | Cost is acceptable | Predicted |
| --- | --- | --- | --- | --- |
| Evasion | undefended accuracy under attack at most 0.30 | defended accuracy under attack at least 0.70 | clean accuracy drops at most 0.03 | holds, no cost |
| Poisoning | backdoor rate at least 0.80 | backdoor rate after the defense at most 0.10 | clean accuracy drops at most 0.03 | **defense fails its bar**: about 0.4 to 0.8 of triggers still work |
| Inference | attack AUC at least 0.65 | attack AUC at most 0.55 | clean accuracy drops at most 0.03 | holds, but **fails the cost bar**: drops about 0.05 to 0.10 |

Sanity check for evasion: with an unlimited budget the attack must take the defended
model to 0.05 accuracy or lower. Otherwise the defense is hiding gradients and its
score does not count.

---

# Round two: stronger attacks

Written 2026-12-31 and committed before the recorded round-two runs. Settings were
chosen and checked on development seed 100. The question for each defense is whether
its round-one verdict survives an attacker who tries harder.

Seeds: evasion 0 to 4, poisoning 0 to 9 (round one varied a lot between seeds),
inference 0 to 2 (each seed trains 64 models per condition and attacks all of them).

| Experiment | What is new | Bar | Predicted |
| --- | --- | --- | --- |
| Evasion | Six attacks from two toolkits (ART and Foolbox), including a black-box one. An image is safe only if every attack fails. Both models now train for 60 epochs | Worst-case defended accuracy at least 0.70 | Holds at about 0.72 to 0.76, within 0.02 of ART's PGD alone |
| Poisoning, clustering | Ten seeds, 20, 60 and 120 poisoned rows | Mean backdoor rate at most 0.10 | Fails at all three |
| Poisoning, neighbor label check | A defense that uses no trained model: drop rows whose label disagrees with their nearest neighbors | Same | **Holds at 20 rows, fails at 60 and 120.** The attacker beats it by poisoning more |
| Poisoning, clean label | Trigger on images whose labels stay correct | Attack must reach 0.80 to count | The attack does not land, so it says nothing about either defense |
| Inference, DP-SGD | LiRA, a stronger shadow-model attack | LiRA AUC at most 0.55 | Holds, at about 0.53 |
| Inference, early stopping | Train 8 epochs instead of 100. A cheap alternative | Same | Fails at about 0.60, but improves accuracy |

LiRA must reach AUC 0.70 with no defense, or the inference rows do not count.
