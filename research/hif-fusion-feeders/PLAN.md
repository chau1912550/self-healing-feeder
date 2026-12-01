# Edge HIF sensor on the 11 other test feeders, one zone model per feeder (simulation only)

Written 2026-11-30, before any code or run. Everything here is an OpenDSS simulation; the arc current shapes come from
measured VeHIF recordings, their amplitudes from the simulation. Nothing is measured on a real feeder.

## 1. The problem

`results/slg400/feeders.json` (`research/slg400-power-balance/PLAN.md` sections 7 and 8): on the 11 other test feeders,
each with its own zone model trained on its own simulated faults and tested on unseen buses, the model with the main
study's magnitude features (M0) is under 90% on 400 Ω ground faults on nine feeders. Adding zone power balance (M1)
did not help on any of them (H2 fail). The 60 Hz readings the devices already report do not hold enough to place these
faults: the fault current is a few amperes or less, inside the reading noise and the load drift.

## 2. The new information

A ground fault through grass, soil or a branch is an arc. Its current is not a clean 60 Hz sine: it carries even and
odd harmonics, a DC offset, a different peak on each half cycle, and it goes out and restrikes from cycle to cycle.
A 60 Hz phasor throws all of that away. The Tier-1 edge sensor (`hif_sensor/`) keeps it: a clamp CT on the residual
current at a switch, a 2 kHz anti-alias filter, a 12-bit ADC at 15.36 kHz, 16 features over 8-cycle windows and a
frozen 504-byte int8 network, which reports two numbers per device: `p_hif` (arc score, 0 to 1) and `hif_alarm`
(1 after three windows in a row over the threshold).

Where it helps a zone model: the arc's harmonic current flows only between the source and the fault, so the devices on
that path see the arc signature and the others do not. The pattern of scores along the zone tree points at the zone even
when the 60 Hz change is lost in noise.

Evidence so far, IEEE 123 only (`results/hif_fusion_vehif/passive_ieee123.json`, `research/hif-fusion-realistic/PLAN.md`
Appendix V): with real VeHIF arc shapes, the zone model with the sensor's two numbers per device is right on 57.1% of
400 Ω ground faults against 35.1% without them. This study asks whether that gain holds on the other 11 feeders.

## 3. What is run

Script `scripts/hif_fusion_feeders.py` (to be written after this plan), Kaggle notebook
`notebooks/kaggle_hif_fusion_feeders.ipynb`. IEEE 123 is not run again: its result above exists and used the same
method.

### 3.1 Feeders, zones and faults: the same as `research/slg400-power-balance/PLAN.md` section 7

- Same feeders, zone trees and fault buses (`scripts/slg400_feeders.py:grid_for`), same fault cases
  (`shf.faults.fault_cases`), same load scenarios, same seed, same per-zone loading and pre-to-post drift, arcing
  ground faults from 100 Ω (`faults.sample_arc_resistance`), CT/PT bias and noise floors, drawn in the same order.
- Added per fault, with no random draw: one more OpenDSS solve with the post-fault loads and the fault disabled, the
  noise-free device currents before, after the drift and after the fault, and the fault current
  (`hif_fusion.fault_current_rms`). These give each device's fault-only residual change and its drift-only change, as
  in the earlier fusion runs (`research/hif-fusion-realistic/PLAN.md` section 3).

### 3.2 Tier 1 at every device (frozen, never trained on these feeders)

- Model: `hif_sensor/results/model_int8.npz`, SHA-256 checked before scoring, weights and threshold unchanged (Phase 0,
  never trained on VeHIF), the same file as the IEEE 123 run.
- Waveforms: `hif_fusion.synthesize_event_edge` with the arguments of the realistic runs, code unchanged:
  - a fault is an arc if `hif_fusion.is_arcing_hif(ftype, R, I_fault)` holds (ground fault, R from 100 Ω, fault current
    at most 45 A; the rule locked in `research/hif-fusion/PLAN.md` section 3, not tuned per feeder);
  - the arc shape is a randomly chosen real VeHIF recording (`SHF_ARC_BANK`, built on Kaggle by
    `scripts/build_vehif_arc_bank.py` from the recordings Phase 1 used), scaled by each device's fault-only residual
    change, and added only on devices on the source-to-fault path (`hif_fusion.passive_arc_path_mask` on the feeder's
    zone tree); the drift goes in as a plain 60 Hz step;
  - each device's background residual, its range clip and the background disturbances (load step, capacitor switching,
    inrush, motor start, arc welder, non-linear load) on any device with the probability of the earlier runs.
- Tier-1 random draws come from their own seeded stream, so the 60 Hz faults, noise and features are exactly those of
  the slg400 sweep.

### 3.3 Tier 2: one zone model per feeder (owner, 2026-11-30)

- Each feeder gets its own models, trained and tested on its own faults: 5-fold GroupKFold by fault bus (every test
  fault is on an unseen bus), the main study's GBDT settings, 15% one-device dropout in training.
- **M0:** the 15 magnitude features per device of `research/slg400-power-balance/PLAN.md` section 7.
- **E:** M0 plus `p_hif` and `hif_alarm` per device.
- The sensor sits in the same box as the device's CT/PT, so when a device is missing (training dropout and the
  missing-device test), its 60 Hz columns and its two Tier-1 columns are blanked together.

### 3.4 Reported per feeder

Overall accuracy; ground faults by resistance; 400 Ω ground faults for M0 and E, also split into steady and
intermittent arcs; phase faults (3PH, LL, LLG) and low-resistance ground faults (0.01 to 50 Ω); worst single device
offline. Diagnostics: share of 400 Ω ground faults that count as arcs under the rule above and their fault current
(median, lowest, highest); Tier-1 alarm rate on path devices for arcing faults; alarm rate on devices off the path and
on non-arcing faults (false alarms).

## 4. Criteria (set now, before the run)

- **C0 (check):** per feeder the fault list (bus, type, resistance, scenario) equals the slg400 run's, and M0's 400 Ω
  accuracy is within 1.0 point of `results/slg400/feeders.json`. If not, the comparison of E with M0 still stands (same
  faults in this run), the difference is reported, and this run's M0 is not presented as equal to the earlier one.
- **Evaluable feeder:** at least 30 converged 400 Ω ground faults.
- **Room to improve** (M0 under 90% at 400 Ω): E *helps* if it gains at least 5.0 points at 400 Ω, loses no more than
  0.5 points overall, on phase faults and on 0.01 to 50 Ω ground faults, and its worst single device offline is no more
  than 1.0 point below M0's.
- **Ceiling** (M0 at 90% or more): E *holds* if it loses no more than 1.0 point at 400 Ω, with the same three guards.
- **F1 pass:** E helps on at least two thirds of the room-to-improve feeders and no ceiling feeder breaks.
  **F1 partial:** E helps on at least one room-to-improve feeder and on fewer than two thirds. **F1 fail:** otherwise.

The bars are those of `research/slg400-power-balance/PLAN.md` section 7, so the two results compare. No feature,
setting, rule or threshold is changed after any result is seen; a failure is reported as a failure.

**Expected before the run (a prediction to check, not a criterion):** the gain should be smallest where a 400 Ω fault
draws the least current, because Tier 1 detects fewer real arcs at low current (`hif_sensor/results/real_vehif.json`,
`by_peak_fault_current_A_rms`): the 0.42 kV EU LV feeder above all. IEEE 37 is a three-wire delta feeder with little
ground current. On the highest-voltage feeders some 400 Ω faults may draw more than the 45 A of the arc rule; those are
not arcs here and Tier 1 sees only a 60 Hz step on them.

## 5. Where it runs and what it writes

- Kaggle (owner, 2026-11-30), CPU session: GBDT only, no network training that needs a GPU. Code from the Kaggle code
  bundle rebuilt from the git-tracked files; the VeHIF dataset attached for the arc bank. If one session is too short
  for all 11 feeders, the feeders are split over kernels, as in the twelve-feeder benchmark.
- Before Kaggle: a local smoke test on a handful of IEEE 13 faults to time one fault and check the code. Its output
  goes to the session's scratch folder, never to `results/`.
- Per-feeder parts in `archive/generated/hif_fusion_feeders_parts/` (not in git); `--merge` writes
  `results/hif_fusion_feeders/summary.json` with run record `hif_fusion_feeders`. Kaggle outputs come in only through
  `scripts/archive.py pull`; a run record written on Kaggle is never re-recorded here.

## 6. Limits known before the run

- Simulation: OpenDSS phasors, quasi-steady harmonic superposition, simulated CT, filter, ADC and background loads.
- The arc shapes are measured, but from a 22 kV, 50 Hz vegetation-fault test resampled to 60 Hz, and their amplitudes
  come from the simulated fault current at each feeder's voltage.
- Tier 1 was trained on simulated arcs; on the real recordings alone it detects fewer (`hif_sensor/results/real_vehif.json`).
- Deploying this needs a sensor sampling at 15.36 kHz or more at every monitored switch; 60 Hz SCADA polling cannot
  give `p_hif`.
- A gain here shows the information is in the waveform in this simulation; it does not show the method works on a real
  feeder, which needs field records with confirmed fault locations.

## 7. Results (2026-11-30, `results/hif_fusion_feeders/summary.json`, run record `hif_fusion_feeders`)

Run on Kaggle in three CPU kernels (`shf-hif-fusion-feeders-g1`, `-g2`, `-g3`), pulled with `scripts/archive.py pull`
into `archive/kaggle/<kernel>/pull-<UTC>/` and merged here with `--merge`; nothing was changed after any result was
seen. Tier 1 was the frozen model (SHA-256 checked on Kaggle) with the 250 measured VeHIF arc shapes. Every fault
converged except on EPRI J1, as in the slg400 run.

**F1: partial.** Ten feeders had room to improve (M0 under 90% on 400 Ω ground faults in this run) and E helped on one
of them (EU LV); the ceiling feeder (EPRI M1) held. Per feeder, 400 Ω ground faults, with what the sensor saw:

| Feeder | M0 | E (with sensor) | Gain (points) | 400 Ω fault current (median) | Alarms on path devices, arcing faults | Alarms off the path | Judgement |
|---|---|---|---|---|---|---|---|
| IEEE 34 | 87.3% | 86.5% | -0.7 | 16.31 A | 47.3% | 1.6% | room: does not help |
| IEEE 37 | 48.5% | 59.6% | +11.1 | 1.93 A | 36.4% | 4.2% | room: does not help |
| IEEE 13 | 18.4% | 23.0% | +4.6 | 3.01 A | 22.6% | 0.4% | room: does not help |
| EU LV | 13.9% | 31.3% | +17.4 | 0.31 A | 14.4% | 0.6% | room: helps |
| IEEE 8500 | 64.5% | 73.8% | +9.2 | 8.50 A | 32.3% | 0.5% | room: does not help |
| EPRI Ckt5 | 75.6% | 77.0% | +1.5 | 8.68 A | 32.5% | 0.3% | room: does not help |
| EPRI Ckt7 | 79.2% | 82.5% | +3.2 | 9.05 A | 43.6% | 1.5% | room: does not help |
| EPRI Ckt24 | 85.4% | 86.7% | +1.3 | 21.72 A | 36.2% | 0.7% | room: does not help |
| EPRI J1 | 79.7% | 83.2% | +3.5 | 8.95 A | 34.6% | 0.9% | room: does not help |
| EPRI K1 | 69.8% | 68.8% | -0.9 | 9.59 A | 39.8% | 1.0% | room: does not help |
| EPRI M1 | 94.4% | 94.6% | +0.3 | 8.69 A | 31.8% | 3.7% | ceiling: holds |

`harness/facts.toml` (`hif_fusion_feeders_table`) checks the M0, E and gain columns against the result file.

What the table says:
- The sensor raises 400 Ω accuracy on nine of the eleven feeders, by 5 points or more on three (EU LV, IEEE 37,
  IEEE 8500). Only EU LV passes every guard. IEEE 37 and IEEE 8500 gain at 400 Ω but lose more than 0.5 points on
  0.01 to 50 Ω ground faults, so by the rule written before the run they do not count. On IEEE 34 and EPRI K1 the sensor
  does not help at 400 Ω; on K1 it also lowers overall accuracy.
- The prediction in section 4 was wrong for EU LV: it has the smallest 400 Ω fault current and the lowest alarm rate on
  path devices, yet the largest gain. Its M0 is the lowest, so a few correct alarms add the most. This was not tested.
- Tier 1 raises an alarm on fewer than half of the path devices during an arcing fault on every feeder, with real arc
  shapes. This, not the zone model, is what limits the gain; the same frozen detector catches 56.0% of the real
  recordings on their own (`hif_sensor/results/real_vehif.json`).

**C0: holds for the data, not for the M0 accuracy.** On every feeder the fault list equals the slg400 run's and the M0
features equal it to rounding (`C0.m0_feature_max_abs_diff` in the result file). Yet M0's 400 Ω accuracy differs by more
than 1.0 point on seven feeders (for example IEEE 34, IEEE 13 and EPRI K1; `C0.slg400_m0_400` against
`C0.this_m0_400`). The models were trained by the same code on the same numbers; the slg400 run used scikit-learn 1.9.1
on this computer, Kaggle a different version (this run did not record it; the earlier Kaggle fusion run recorded 1.6.1).
A diagnostic re-score of the EPRI K1 part on this computer gave back the slg400 run's M0 accuracy; it is not saved as a
result. So the per-feeder GBDT accuracy at 400 Ω depends on the library version by up to tens of points on some feeders
(sections 8 and 9: the version changes which buses each fold holds out, and the training itself).
E against M0 inside this run stays a fair comparison (same library, same faults, same folds), but M0 values from runs in
different environments must not be compared, and the 5-point bar sits inside that spread. From now on each part records
its library versions (`scripts/hif_fusion_feeders.py`).

What does not follow: this is still a simulation with measured arc shapes on simulated feeders; nothing here shows the
method on a real feeder.

## 8. Stability check (set 2026-11-30, after the C0 diagnosis on M0 only, before any re-score of E)

**Why.** C0 (section 7) found the same data giving a different M0 accuracy at 400 Ω on seven feeders. A diagnosis on
EPRI K1, scoring M0 only, found the cause: `GroupKFold` gives every bus the same weight here (each bus has the same
number of faults), so which buses each fold holds out comes down to how the library breaks ties when it sorts them.
scikit-learn 1.9.1 on this computer sorts them one way (a stable sort) and gives back the slg400 run's M0; the older
tie-break (an unstable sort) moves M0 at 400 Ω on K1 by more than the 5.0-point bar. So the score of one split of the
buses is not stable, and the library version only decides which split a run gets. The diagnosis is not saved as a
result; section 9 will report the spread from a saved run.

**What is run.** The feature parts of the section 7 run, as pulled on 2026-11-30 (`archive/kaggle/shf-hif-fusion-feeders-g*/pull-*/`),
with no new simulation and no change to Tier 1's outputs. `scripts/hif_fusion_stability.py` scores M0 and E again on
ten splits of the buses that the script defines itself, the same on every computer and library version: the feeder's
buses sorted by name, shuffled with numpy's legacy `RandomState(seed)` for seeds 0 to 9, and cut into five groups of
near-equal bus count. Everything else is section 3.3: the same model settings, the 15% one-device dropout (drawn with
the split's seed) and the same missing-device test. Section 4's judgement is applied to each split, with that split's
own M0. Each part records the SHA-256 of the feature file it read and its library versions; the merge refuses parts
read from other files than the pulled ones or made with different scikit-learn versions.

**Criteria (set now, before any re-score of E).**
- **S1, per feeder:** *stable help* if section 4 says "room: helps" in at least 8 of the 10 splits; *stable no help* if
  in at most 2; *split-dependent* otherwise. A ceiling feeder is *broken* if it breaks in 3 or more splits.
- **S2, overall:** section 4's F1 rule with room to improve meaning a mean M0 under 90% at 400 Ω over the 10 splits,
  *helps* meaning stable help, and *broken* as in S1.
- **S3, spread:** per feeder, the range (highest minus lowest over the 10 splits) of M0 at 400 Ω and of E's gain. Where
  M0's range is larger than 5.0 points, a single-split result on that feeder cannot carry a 5-point claim.

**What it changes.** Section 7's F1 (partial) stays the verdict of the run as registered; nothing in section 7 is
rewritten. Section 9 reports S1 to S3 beside it. If the two disagree, both are stated with their spread; which one the
paper leads with is the owner's decision.

**Expected (a prediction, not a criterion):** M0's 400 Ω range exceeds 5.0 points on at least half of the feeders; EU LV
is a stable help; IEEE 37 and IEEE 8500, which missed a guard narrowly, are split-dependent.

**Where it runs.** Kaggle CPU (owner, 2026-11-30: long jobs go to Kaggle), three kernels `shf-hif-fusion-stability-g1`
to `-g3` that read the three section 7 kernels' outputs as their input and the code bundle; one local smoke test (one
split, IEEE 13, output to the session's scratch folder) first. Parts are pulled with `scripts/archive.py pull` and
merged here into `results/hif_fusion_feeders/stability.json`, run record `hif_fusion_stability`.

## 9. Stability results (2026-12-01, `results/hif_fusion_feeders/stability.json`, run record `hif_fusion_stability`)

Run on Kaggle in three CPU kernels (`shf-hif-fusion-stability-g1` to `-g3`) that read the section 7 kernels' outputs,
pulled with `scripts/archive.py pull` and merged here with `--merge`. The merge checked that every part read the pulled
section 7 feature file (SHA-256) and that all parts used one scikit-learn version (1.6.1, recorded in the
result file). Nothing was changed after any result was seen.

**S2: partial**, the same verdict as F1 in section 7. One of the ten room-to-improve feeders is a stable help (EU LV),
two depend on the split, seven are a stable no help, and the ceiling feeder holds. Per feeder, 400 Ω ground faults over
the ten splits:

| Feeder | M0 at 400 Ω, mean (lowest to highest) | E at 400 Ω, mean | Gain in points, mean (lowest to highest) | Splits where E helps | S1 |
|---|---|---|---|---|---|
| IEEE 34 | 86.9% (78.3% to 90.6%) | 86.9% | +0.0 (-3.4 to +1.5) | 0 of 10 | stable no help |
| IEEE 37 | 44.1% (37.0% to 48.8%) | 58.1% | +14.0 (+10.5 to +16.7) | 1 of 10 | stable no help |
| IEEE 13 | 19.3% (9.2% to 25.3%) | 24.8% | +5.5 (+1.1 to +11.5) | 5 of 10 | split-dependent |
| EU LV | 12.8% (10.7% to 14.4%) | 29.6% | +16.8 (+15.2 to +19.6) | 10 of 10 | stable help |
| IEEE 8500 | 62.8% (55.0% to 67.7%) | 69.4% | +6.5 (+4.3 to +8.2) | 6 of 10 | split-dependent |
| EPRI Ckt5 | 75.0% (71.1% to 78.5%) | 76.9% | +1.9 (-1.9 to +4.4) | 0 of 10 | stable no help |
| EPRI Ckt7 | 74.3% (63.4% to 78.8%) | 77.8% | +3.5 (+2.2 to +5.0) | 0 of 10 | stable no help |
| EPRI Ckt24 | 84.1% (75.1% to 86.7%) | 85.2% | +1.1 (-1.0 to +2.9) | 0 of 10 | stable no help |
| EPRI J1 | 77.9% (72.6% to 81.3%) | 81.2% | +3.3 (+0.3 to +5.8) | 1 of 10 | stable no help |
| EPRI K1 | 80.1% (69.1% to 85.8%) | 81.0% | +1.0 (-0.9 to +2.8) | 0 of 10 | stable no help |
| EPRI M1 | 94.1% (93.5% to 94.6%) | 94.5% | +0.4 (+0.0 to +1.1) | 0 of 10 | ceiling: holds |

`harness/facts.toml` (`hif_fusion_stability_table`) checks these columns against the result file.

What the table says:
- **EU LV is the one stable help.** The sensor helps in every split, and its lowest gain is above the 5-point bar.
- **IEEE 37 gains a lot at 400 Ω in every split, but does not count.** In nine of the ten splits E loses more than half a
  point on 0.01 to 50 Ω ground faults, so by the rule written before the run it is not a help. The gain is real; so is
  the small cost on low-resistance ground faults.
- **IEEE 13 and IEEE 8500 depend on the split.** The sensor helps in about half of the splits. Section 7 counted both as
  no help; that came from one split.
- **The other six room-to-improve feeders** (IEEE 34, EPRI Ckt5, Ckt7, Ckt24, J1, K1) gain little on average and are a
  help in at most one split. EPRI M1 holds at its ceiling in every split.
- **S3:** M0's 400 Ω range is over 5 points on 9 of 11 feeders. A
  single-split 400 Ω accuracy on these feeders cannot carry a 5-point claim. That holds for every single-split per-feeder
  result in this project, including the power-balance comparison of `research/slg400-power-balance/PLAN.md`, which was
  not re-scored (owner, 2026-11-30: the 400 Ω question closes with this check).

The prediction in section 8 was right on three counts (the M0 range over 5 points on at least half the feeders, EU LV a
stable help, IEEE 8500 split-dependent) and wrong on IEEE 37, which is a stable no help by the guard, not
split-dependent.

**A correction to section 8.** Section 8 says the library version only decides which split a run gets. That is not the
whole story. The section 8 smoke test scored IEEE 13's split 0 on this computer (scikit-learn 1.9.1) and got a different
M0 and E from the same split on Kaggle (1.6.1). The bus split is the same on both (numpy's legacy `RandomState`);
the model's training, the one-device dropout draws (numpy's newer `Generator`), or both, are not; which one was not
tested. So within one environment the ten splits measure how much the choice of test buses moves the score; across
environments the score moves for both reasons, and reproducing a number exactly needs the library versions each part
records. The smoke-test output is not a result.

**For the paper** (owner, 2026-11-30: freeze after this check): section 7's F1 and this S2 are reported together. The
sensor is a stable help at 400 Ω on EU LV only; every 400 Ω gain is given as its mean and range over the ten splits, and
no claim rests on one split.
