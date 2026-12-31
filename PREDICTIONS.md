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
