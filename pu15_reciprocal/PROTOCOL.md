# Reciprocal evaluation of frequency masking on PU15

*False alarms on held-out bearings after source-free adaptation with frequency masking*

## Which materials answer which question?

| Question | Material to consult |
| --- | --- |
| How were the network, consistency objective and second-view transformations implemented? | [Original RNC code, revision 57839c5](https://github.com/sidneyren2022-byte/rnc-bearing-sfda/tree/57839c57b7665f15e56b91f9942ed5f2149bfb8f) |
| Which experiments do the commands and results in the main README describe? | The [original RNC experiments](https://github.com/sidneyren2022-byte/rnc-bearing-sfda/blob/57839c57b7665f15e56b91f9942ed5f2149bfb8f/README.md), including their recording splits and model-selection procedure |
| How were physical bearings assigned in the reciprocal study? | The protocol below, Sections 2 and 3 of the study, and Online Resource 1 |
| How can I check the paired results from exported scores and decisions? | The README and verification script in the study's Online Resource 2 |

Running the original commands alone will not reproduce the reciprocal study. The two protocols use different source splits, adaptation pools and evaluation procedures.

## How the reciprocal comparison works

The five triplets follow [Lessmeier et al., Table 10](https://doi.org/10.36001/phme.2016.v3i1.1577). Each contains one healthy, one outer-ring and one inner-ring bearing.

| Group | Healthy | Outer ring | Inner ring |
| --- | --- | --- | --- |
| G1 | K001 | KA04 | KI04 |
| G2 | K002 | KA15 | KI14 |
| G3 | K003 | KA16 | KI16 |
| G4 | K004 | KA22 | KI18 |
| G5 | K005 | KA30 | KI21 |

We used all ten unordered pairs of triplets. The four transfers were P0 to P1 and back (1,500 and 900 rpm at 0.7 N·m) and P0 to P2 and back (0.7 and 0.1 N·m at 1,500 rpm). Radial load was 1,000 N. Training seeds were 0, 1 and 2.

1. **Source.** For each pair, use the nine bearings in the three remaining triplets. Fit on source recordings 1–12 and select the checkpoint by accuracy on source recordings 13–14. Both paired triplets are excluded.
2. **Adaptation.** Start two copies from the same source checkpoint. Adapt each copy on target recordings 1–14 of just one triplet in the pair. Each pool has 840 windows. The optimizer receives no target labels. Use the final state after 30 epochs.
3. **Testing.** Score each copy on target recordings 15–20 of both triplets without test-time perturbations. Exclude the 20 retained windows of KA04 recording 18 at P1 from scoring because they duplicate recording 17. The same test waveforms appear under both adaptation assignments.
4. **Pairing.** Holding the test triplet fixed changes which bearings supplied adaptation data. Holding the fitted models fixed changes the test bearings. The two analyses reuse the same evaluations.

For a G1/G2 pair, G3–G5 supply source data. On the same G2 test recordings, the copy adapted on G2 gives the *seen* comparison and the copy adapted on G1 gives the *held-out* comparison. All three adaptation bearings change together.

## What “held out” means here

The holdout applies within each fit. During development, target scores on pairs 1–5 informed the research questions and the choice of an adaptation learning rate of 0.0001 over 0.0005. Some controls on pairs 6–10 were also inspected before all settings were complete. These additional pairs reuse the same physical specimens. The study is exploratory.

## Checking the reported comparisons

The two digits in A00, A10, A01 and A11 indicate masking and noise, respectively. A00 still uses a second view and consistency loss. The masking contrast is `[(A10 − A00) + (A11 − A01)] / 2`. The joint contrast is `A11 − A00`. Retaining second-view batch normalization updates is examined separately.

Run the following in the bundled ESM_2 directory. Python 3.8 or later is sufficient.

```bash
python3 -B check_summaries.py
```

The script checks summaries against exported panel scores, decisions and counts. Files 29–31 cover the distribution within the fixed-pool subset, vote contrasts and changes in detection by voting rule and group pairing. The archive omits raw signals, per-window probabilities and trained weights. Independent reconstruction of probability rankings, resolution of tied votes and comparisons of individual model parameters require those underlying records.

[Return to the reproduction guide](README.md)
