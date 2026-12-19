# Verdict thresholds: rationale (SPEC §4.3, `src/eeg_nullcheck/core/locked.yaml`)

These are **pre-registered judgment calls**, chosen before any NullCheck probe result on the demo
datasets existed. `scripts/gate1_timing.py` deliberately records no accuracy, so nothing seen
before the lock could have shaped them. They are not derived from data, and the owner signs them
off at Gate 1.

| Setting | Value | Why |
|---|---|---|
| `alpha_red` / `alpha_amber` | 0.01 / 0.05 | Six probes per report. 0.01 for RED keeps the chance of at least one false RED near 0.05 (≈ 0.05/6). With 200 permutations the minimum attainable p is 1/201 ≈ 0.005, so RED is reachable |
| `near_chance_delta` | 0.05 | P3, P5 and P6 compare against the headline's margin over chance. Below 5 pp that margin is too small for "half the margin" or "within 5 pp of the headline" to be stable, so those probes report N/A instead of a verdict |
| `p2_red_gap_pp` / `p2_amber_gap_pp` | 10 / 3, each with CI lower bound > 0 | A 10 pp drop is large enough to change a paper's conclusion in typical BCI accuracy ranges. 3 pp is about the size of a fold-to-fold standard deviation, so smaller gaps aren't flagged. The CI condition stops a noisy gap from being called |
| `rivals_margin` + `rivals_min_above_chance` | 0.05 and +0.10 | A shortcut "rivals" the decoder if it gets within 5 pp of the headline **and** is at least 10 pp above chance. The second condition stops a modest headline (e.g. 0.58) from turning every weak shortcut RED |
| `half_delta_fraction` | 0.5 | The shortcut explains at least half of the headline's margin over chance. Used for P3 AMBER and P5 RED |
| `p4_classifier_min_above_chance` | 0.15 | Trial position alone predicting the label 15 pp above chance indicates strong block structure. In randomized designs it stays near chance |
| `p4_lag1_min_above_expected` | 0.15 | Within-run consecutive-label agreement 15 pp above its permutation expectation indicates blocked or counterbalanced sequences (NC-12) |
| `n_perm_estimator` / `n_perm_cheap` | 200 / 1000 | Cost. Estimator nulls reuse cached unsupervised features for built-in pipelines (NC-11) |
| `bootstrap_b` | 10,000 | Subject-level CIs on predictions are cheap |

The owner signs off here at Gate 1: Varun Bajpai (2026-12-17, verified 2026-12-19)
