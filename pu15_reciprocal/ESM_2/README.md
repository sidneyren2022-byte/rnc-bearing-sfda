# Online Resource 2 | Paired scores, bearing decisions and reproducible contrasts

**False alarms on held-out bearings after source-free adaptation with frequency masking**

Journal of the Brazilian Society of Mechanical Sciences and Engineering

Zhimin Ren and Yi Bao

Department of Intelligent Manufacturing, Changzhou Vocational Institute of Textile and Garment, Changzhou 213164, China


## What is included

These files provide scores, decisions and paired contrasts from a study of source-free adaptation using 15 Paderborn bearings. They support the numerical results in the manuscript and supplementary text. The unit is a repeated evaluation on a specified test group. Repeated use of the same bearings, windows and checkpoints makes the rows dependent.

Each fit excluded both target triplets from source training and validation. The held-out triplet also supplied no adaptation data for that fit. Target labels were absent from optimization. During development, target scores on pairs 1–5 informed the questions and the choice of adaptation learning rate (0.0001 over 0.0005). The authors also examined some control results for pairs 6–10 before all settings were complete. Both sets of pairs cover the same 15 specimens. The results are exploratory.

## Verify the results

Extract the archive and open a terminal in the directory containing the 31 CSV files, this README, the Python script and SHA256SUMS. Python 3.8 or later is sufficient. No package installation, network access, model training or GPU is needed.

```bash
python3 -B check_summaries.py
```

The default command only reads files. It checks the manifest and file integrity, reconstructs six window metrics from the three class counts for each bearing, checks the aggregate results against the panel data and verifies all 16 exploratory files. It also checks the reciprocal contrast for all 120 combinations of pair, transfer and seed. It prints the main table values, the worked example in Online Resource 1 (Sect. S8.3) and selected contrasts. A successful run ends with PASS. The absolute tolerance of 10⁻⁸ allows for decimal rounding. The checks use the exported AUC values, resolved votes and parameter comparisons. They cannot recover the original probabilities or weights.

To save the independently recomputed files 16–31, choose a new output directory. The command checks the files in the extracted archive before writing. No original files are overwritten.

```bash
python3 -B check_summaries.py --export new_results
```

Software and summation order can change the last decimal place in the regenerated tables. Compare floating-point values using the stated tolerance. Do not edit the supplied files in a spreadsheet before verifying them.

## Quick start

1. For absolute test scores, open `06_method_means.csv`. Select `role=unseen` to study bearings excluded from the adaptation pool.
2. For the main effect of masking, open `07_effects.csv` and select `scope=all`, `effect=mask`. Read the rows for `seen`, `unseen` and `gap`. A positive change in false alarms indicates deterioration.
3. To reconstruct a contrast, match the rows of `04_panel_scores.csv` by pair, source, target, seed, test group and role. For each metric, compute half the sum of A10 minus A00 and A11 minus A01. Average over the two test groups and three seeds within each pair and transfer direction. Then average the 40 resulting values equally.
4. For the sensitivity analysis excluding G4 only from scoring, select `selection=omit_test`, `group=G4`, `role=unseen` in `11_group_sensitivity.csv`. The `omit_pair` rows answer a different question.
5. To compare the same fitted models across bearings, open `19_fixed_pool_pp.csv`. Restrict to `all_four_seen_zero=True` and average `unseen_mask` across the 155 selected rows. File 29 reports the distribution. The mean is +10.15 percentage points and the median is zero. The rate rose in 75 sets, was unchanged in 54 and fell in 26. This descriptive subset depends on observed outcomes.
6. To examine directional asymmetry, pivot `16_directed_mask_pp.csv` with rows indexed by `adapt_group`, columns by `test_group` and cells equal to `false_alarm`. Omit the diagonal because it belongs to the seen role. For each ordered group pair, the average covers four transfers and three seeds.
7. For the fault votes on G4 after adaptation on G1, select the corresponding row of `27_misses_by_direction.csv`. To recover the correct ring counts as well, use `05_bearing_votes.csv` with `adapt_group=G1`, `test_group=G4`, `truth` in {1, 2} and the desired method. Count the rows with `vote=truth`.
8. For three-class plurality votes, open `30_vote_effects_pp.csv`. The masking contrast increased false alarms by 13.33 percentage points and detection by 0.10 points. The joint contrast increased them by 20.83 and 1.46 points, respectively.
9. For changes in fault detection from A00 to A11, use `31_detection_transitions.csv`. Under three-class plurality, 23 recoveries and 16 new misses gave seven additional detections on balance. Under each binary rule, 25 recoveries and 15 new misses gave ten additional detections on balance.

## Worked example of the two pairings

For the masking contrast on healthy-window false alarms, select pair 1, transfer P0 to P1 and seed 2 in `19_fixed_pool_pp.csv`. Each cell below gives the average of the two conditional masking effects in percentage points (pp). To recover a cell from `04_panel_scores.csv`, fix the same pair, transfer, seed, adaptation group and test group and use the formula for `mask` below.

| Adaptation group | Test G1 | Test G2 | Held-out minus seen at fixed fitted models |
|---|---:|---:|---:|
| G1 | −1.25 | +15.00 | +16.25 |
| G2 | 0.00 | 0.00 | 0.00 |
| Held-out minus seen at fixed test group | +1.25 | +15.00 | |

The diagonal contains the seen effects. For G1 as the adaptation group, the held-out result on G2 is paired with the seen result on G1. For G1 as the test group, the held-out result after adaptation on G2 is paired with the seen result after adaptation on G1. The two sets of differences each average +8.125 pp. Their individual entries differ. A question conditional on the seen result of a particular fitted model therefore requires row-wise matching.

The script checks that both averages match the contrast left after subtracting each row mean and each column mean and adding back the grand mean. It performs this calculation for each pair, transfer and seed before averaging. The identity concerns the measured table of effects. Replacing an adaptation group changes all three bearings together.

## Shared conventions

- CSV files use UTF-8, commas and decimal points. Fields ending in `_pp` and all score changes in filenames ending in `_pp.csv` are expressed in percentage points. Absolute rates, macro F1 scores and AUCs use a 0–100 scale. Counts are integers. Rates and changes are stored to ten decimal places. Flags in the exploratory files use True and False.
- `pair` indexes two target groups. The remaining three groups supplied the source training and validation data. `source` and `target` denote operating conditions. P0 is 1,500 rpm and 0.7 N·m, P1 is 900 rpm and 0.7 N·m, and P2 is 1,500 rpm and 0.1 N·m. Radial load is 1,000 N throughout. Transfers cover P0 to P1, P1 to P0, P0 to P2 and P2 to P0. Seeds are 0, 1 and 2.
- `test_group` identifies the three bearings evaluated together. `adapt_group` supplies 840 unlabeled windows from recordings 1–14. Only recordings 15–20 enter scoring. Within each fit, both target groups are excluded from source training and validation. A role is `seen` if the adaptation group matches the test group or `unseen` if it is the other group. The unchanged source has role `base` and adaptation group `none`. The `gap` in an effect file is the unseen change minus the seen change on matching test panels.
- Class codes are 0 for healthy, 1 for an outer-ring fault and 2 for an inner-ring fault. All three members of a test group normally supply 120 test windows each. For KA04 under P1, the 20 retained windows from recording 18 duplicate recording 17 and were excluded. This leaves 100 windows for KA04 in those panels. These files use the cleaned data throughout.
- Each method and adapted role has 240 evaluations, covering ten pairs, four directions, two test groups and three seeds. Source contributes one set of 240 evaluations. Each bearing occurs in four pairs, giving 48 votes per adapted method and role. The repeated votes are decisions on 15 individual bearings.

## Data dictionary

### Design and model settings

- **01_pairs.csv** lists target groups in manuscript order. The first five pairs are `initial` and the remaining five are `added`. The first named group supplies pool B and the second supplies pool A. The last field lists the three source groups in loading order. For pairs 1–5, start after the second target group and continue in cyclic order. For pairs 6–10, use ascending group order. The supplementary text gives the loading and randomization procedures.
- **02_groups.csv** maps group identifiers to the three physical bearings in class order.
- **03_configurations.csv** lists 17 evaluated methods, counting the five fixed random assignments separately. Binary switches use 1 for enabled and 0 for disabled or absent. `Source` is the unadapted checkpoint and `AdaBN` recalibrates that checkpoint. `AaD` uses the neighborhood objective alone. All other gradient-based methods add either random or recording-based blocks of ten windows. The two digits in A00, A10, A01 and A11 enable masking and noise, respectively. The four methods all include a second view, a circular shift, amplitude gain and a consistency term. This term is half the mean KL divergence from detached weak-view probabilities to second-view probabilities. `retain_view2_BN` concerns only the stored running statistics and counters. `BN_only` retains the second pass's statistics without the consistency term. `RNC` retains both. `N+S` has no second view. The suffix `_cal` indicates a frozen model after recalibration with clean adaptation inputs. The two training counts describe the parent model before any clean recalibration. The clean step takes no optimizer steps.

### Matched observations

- **04_panel_scores.csv** contains 7,920 rows. The first eight fields identify an evaluation. `n_windows` gives its cleaned window count. The final three fields give the class chosen for the healthy, outer-ring and inner-ring members of the group. Score definitions appear below.
- **05_bearing_votes.csv** contains 23,760 rows. The same eight fields plus `bearing` identify a row. `truth` is the true class. Three counts give the numbers of windows assigned each class. `vote` is the class with the highest count. `vote_tie=1` flags a tie for the largest count. The decision among tied classes uses the largest mean class probability, followed by class order if needed. All 37 ties have resolved votes in this file.

### Summaries and sensitivity analyses

- **06_method_means.csv** gives equal-weight panel means. `Random_mean` is the arithmetic mean of the five random-assignment scores. It is a summary, with no separate fitted model.
- **07_effects.csv** reports means for all, initial or added pairs. `negative_F1` and `positive_FA` count negative changes in macro F1 and positive changes in false-alarm rate among `n_pair_directions` pair–direction means. Absolute changes up to 10⁻⁸ percentage points are treated as zero for sign counts.
- **08_pair_direction.csv** gives the 40 means for each effect and role. Each mean combines two test groups and three seeds. These rows retain transfer direction.
- **09_equal_targets.csv** gives equal weight to P0, P1 and P2 as target conditions. Both transfers ending at P0 have half the weight of each transfer ending at P1 or P2.
- **10_balanced_selections.csv** covers every selection of five pairs in which each group occurs twice. The `pairs` field lists the selected pair numbers separated by spaces. The 12 overlapping selections are a sensitivity analysis.
- **11_group_sensitivity.csv** includes three distinct selections. `omit_pair` discards all four target pairs involving the named group, leaving 144 panels per role. The group can still supply source data. `omit_test` excludes only that group's test panels, leaving 192. The group may still provide adaptation or source data. `only_test` uses the 48 panels tested on that group. The final two selections are post hoc checks.
- **12_bearing_rates.csv** gives per-bearing results for the four input settings. `fault_window_pct` is the mean percentage of windows assigned either fault label, hence a false-alarm rate for healthy bearings and detection for damaged bearings. `correct_window_pct` requires the correct three-class label. `fault_votes` and `correct_votes` count the corresponding bearing decisions out of `n_votes`. Window percentages are averaged over evaluations.
- **13_vote_sensitivity.csv** compares errors before and after enabling masking or both perturbations. `plurality` uses the three-class vote. The two post hoc binary rules pool all windows assigned either fault class. `at_least_half` alarms at or above 50% and `over_half` requires more than 50%. A miss is a damaged bearing declared healthy. `resolved` and `new` count paired error transitions. Thus errors after equal errors before minus resolved plus new.
- **14_ring_ordering.csv** describes the panel distribution of ring AUC. Quantiles use linear interpolation. `below_10` and `above_90` are strict counts. `swapped` counts voting patterns (0, 2, 1) in true class order and `correct` counts (0, 1, 2). `one_class` counts panels in which all three votes agree. `pair6_mean` uses the 24 G1/G3 evaluations for each method and role.
- **15_parameter_checks.csv** contains 480 paired parameter checks at fixed KL status. Each comparison uses one adaptation group and serves both test groups. `retained` and `discarded_or_absent` indicate whether the model kept the second view's running updates. `max_nonbuffer_gap` is the largest absolute difference across learned parameter entries. BN buffers are excluded.

### Post hoc analyses of adaptation direction, decisions and ranking

Files 16–31 reuse the same observations. They add no training runs or independent test specimens. Each A setting uses its own fitted model. For a **fixed test group**, the seen and unseen evaluations differ in the adaptation pool. For a **fixed adaptation group**, the same fitted models are evaluated first on their own group and then on the partner group. These pairings can produce different joint outcomes. Complete reciprocal coverage makes their overall mean differences equal. Files 19–21 and 29 use the latter pairing to compare seen and unseen outcomes.

- **16_directed_mask_pp.csv** reports the masking effect on false alarms, macro F1, detection and binary balanced accuracy for each of the 20 ordered adaptation and held-out test group combinations. The additional `gap` column is the false-alarm effect on held-out bearings minus its matched effect on the same test bearings after adaptation on their own group. Different unordered pairs have different source groups.
- **17_by_group_pp.csv** retains (`include_only`) or drops (`omit`) each adaptation or test group from the held-out evaluations. Each retained panel has the same weight. The gap uses the corresponding fixed-test comparison. The field `n` counts retained held-out panels.
- **18_gap_by_test_side_pp.csv** averages the masking gap in false alarms over the three seeds, separately for each pair, transfer and test group. Changes within ±10⁻⁸ percentage points have both sign flags set to False.
- **19_fixed_pool_pp.csv** holds the fitted models fixed across test groups within each pair, transfer, seed and adaptation group. `seen_mask` and `unseen_mask` are the masking effects on the healthy window false-alarm rate on the adaptation and partner groups. The flag `all_four_seen_zero` requires zero false alarms on the seen healthy windows under A00, A10, A01 and A11.
- **20_fixed_pool_seed_means_pp.csv** reports the same masking effects after averaging three seeds. Each of the 80 rows retains the adaptation group. A nonpositive seen effect may coexist with nonzero false alarms.
- **21_healthy_vote_transitions.csv** supplies three 4 × 4 cross-tabulations, each totaling 240 matched sets. Filter by `before` and `after`. Rows identify the transition for the seen healthy bearing and columns the transition for the partner healthy bearing. The four states are two healthy votes, a new false alarm, a resolved false alarm and two false alarms. These are bearing decisions, distinct from the window criterion in file 19.
- **22_damaged_votes.csv** gives missed faults, correct ring assignments and wrong ring assignments for each setting in each paired comparison on held-out bearings. The three counts sum to 480 per row. An endpoint reused across comparisons is repeated for clarity.
- **23_per_fault.csv** contains the mean held-out window detection percentage for each of the ten damaged bearings under the four A settings, its masking and joint changes and its correct ring and missed votes out of 48 per setting. Wrong-ring votes are the remaining votes.
- **24_omit_pool_equal_test_pp.csv** excludes the named adaptation group from held-out evaluations and averages the remaining partners within each test group. It then gives each test group weight 1/5. Each row uses 192 held-out panels. The gap compares each retained evaluation with its original fixed-test reference. This differs from the equal panel weighting in file 17.
- **25_vote_patterns.csv** counts patterns among the 240 three-bearing panels per role and method. `different` means that all three votes differ, `swapped` denotes (0, 2, 1) in true class order and `full` denotes (0, 1, 2). `one_class` counts unanimous panels, `one_fault` counts panels unanimous for a fault class, and `alarm` counts false alarms on the healthy member. The categories overlap.
- **26_pattern_transitions.csv** compares A00 and A11 on the same held-out panel. `same_fault_started` indicates a transition from lacking unanimity for a fault class to all three votes indicating one fault class. `new_alarm` indicates a concurrent change from a healthy vote to a fault vote on the healthy bearing. The two flags are calculated separately. Co-occurrence does not establish causation.
- **27_misses_by_direction.csv** counts votes classifying a damaged bearing as healthy for each ordered group pair and each of the four A settings. The denominator is 24 per cell, from two damaged bearings, four transfers and three seeds.
- **28_mask_and_ranking_pp.csv** gives held-out changes for all ten pairs and for each set of five. The `noise_off` and `noise_on` rows compare masking with no masking at fixed noise status. The `mask` row averages these two changes. The `joint` row compares A11 with A00. The AUC columns use the supplied panel AUCs.
- **29_zero_screen_distribution_pp.csv** describes the held-out healthy-window masking effect for the 155 matched sets with `all_four_seen_zero=True` in file 19. To recover the test group for a row in file 19, select the group in its pair (file 01) other than `adapt_group`. The `scope` field identifies all 155 sets, each held-out group G1–G5 separately, or the 118 sets left after excluding G4 as the held-out test group. G4 can still contribute to adaptation or source training. The latter subset differs from the 192 panels in the full-sample G4 test omission in file 11. `n` counts sets. The three direction counts use the tolerance in file 07. Quartiles use linear interpolation at fractional zero-based ranks (n − 1) × 0.25, (n − 1) × 0.50 and (n − 1) × 0.75.
- **30_vote_effects_pp.csv** reports held-out three-class plurality decisions. In each row `n_votes` is the denominator for each setting. A00, A10, A01 and A11 give counts of the named outcome. False alarms use all 240 healthy decisions, while detection and correct ring assignment each use all 480 damaged-bearing decisions. Wrong-ring votes count toward detection alone. To obtain `mask_pp` and `joint_pp`, apply the corresponding formulas below to the four counts and multiply by 100 / `n_votes`.
- **31_detection_transitions.csv** compares held-out damaged-bearing decisions for A00 and A11 using each rule in file 13. The `scope` field selects all 480 decisions, G1 adaptation followed by G4 testing (24), or all remaining decisions (456). `missed_both`, `recovered`, `newly_missed` and `detected_both` partition these decisions. The two `detected` columns labeled by setting give marginal totals. The increase in detections, `net_detections`, equals recoveries minus new misses. A fault vote counts as detection regardless of which ring it names.

## Score definitions

Rows of the confusion matrix are normalized to sum to one before computing `macro_f1`, the arithmetic mean of the three class F1 scores. `false_alarm` is the fraction of healthy windows assigned a fault label. `detection` averages the two damaged bearings' rates of assignment to either fault label. `correct_ring` and `wrong_ring` partition detection and use all damaged windows of each class as denominators. `binary_ba` equals half the sum of detection and healthy specificity.

For `detection_auc`, rank windows by the negative healthy probability. For the post hoc `margin_auc`, rank by the larger fault probability minus the healthy probability. Both AUCs average outer versus healthy and inner versus healthy equally. `ring_auc` compares outer against inner windows using the outer probability divided by the sum of the two fault probabilities, with 0.5 assigned for a zero denominator. All AUCs credit half for ties. AUCs are computed within panels before averaging.

## Contrast definitions

Each expression acts on scores for a matched panel. The same score definitions apply to both roles. In Fig. 2b, the four settings Z00, Z10, Z01 and Z11 correspond to N+S, A11, BN_only and RNC, respectively. For compactness, `N` denotes N+S, `B` denotes BN_only and `R` denotes RNC. In the manuscript, `D` is the held-out effect minus the seen effect on a fixed test group.

| Effect | Formula |
|---|---|
| mask_without_noise | A10 − A00 |
| mask_with_noise | A11 − A01 |
| mask | [(A10 − A00) + (A11 − A01)] / 2 |
| noise | [(A01 − A00) + (A11 − A10)] / 2 |
| mask_by_noise | A11 − A01 − A10 + A00 |
| joint | A11 − A00 |
| KL | [(A11 − N) + (R − B)] / 2 |
| BN_without_KL | B − N |
| BN_with_KL | R − A11 |
| BN | [(B − N) + (R − A11)] / 2 |
| KL_by_BN | R − A11 − B + N |
| before_cal | R − N |
| after_cal | `RNC_cal` − `N+S_cal` |
| change_cal | after_cal − before_cal |

The two conditional masking effects differ by `mask_by_noise`. A01 and A11 use matched Gaussian draws at the same nominal ratio. Because the noise amplitude scales with the input RMS after any masking, they can receive different absolute noise amplitudes. The A comparison discards running-statistic updates from the second view but retains weak-view updates. The BN contrasts above keep the KL setting fixed. Clean recalibration applies to RNC and N+S only. Table 4 uses signed differences, RNC minus N+S. To compare absolute differences, use the held-out rows of file 08. Take the absolute value of each of the 40 differences separately before and after recalibration, subtract the corresponding pre-calibration value from each post-calibration value and then average. This yields −3.56 percentage points for false alarms, compared with −4.21 points for the signed differences.

## Scope and integrity

The archived predictions yielded 2,843,280 scored rows after duplicate removal, representing repeated evaluations of 5,380 distinct windows. In a separate check of the original prediction archive, the authors reconstructed macro F1, the false-alarm rate, detection AUC and ring AUC from window probabilities. Differences from the archived panel scores were below 5 × 10⁻¹⁴ percentage points. All bearing decisions matched. The CSVs supply panel-level results, decisions and summaries. They omit individual probability vectors, waveforms and model weights, so reconstructing probability rankings or independently resolving count ties would require the original prediction archive. The supplied parameter table records the maximum differences from the model comparison. Verifying those differences from scratch would require the original weights. Repeated measurements, votes and balanced selections are dependent. Ranges across selections are descriptive and do not estimate population confidence intervals. No additional training was performed for these summaries.
