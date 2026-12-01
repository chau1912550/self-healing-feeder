# Zone power balance for high-resistance ground faults (IEEE 123-bus, simulation only)

Written 2026-11-30, before any run. Everything here is an OpenDSS simulation of the IEEE 123-bus test feeder with the
main study's fault sweep, noise and load drift; nothing is measured on a real feeder.

## 1. The problem

In the main study (`results/metrics.json`), the zone classifier is right on 91.5% of faults on unseen buses, but on
400 Ω ground faults only 31.3% (magnitudes only 13.3%, FPI rule 1.6%). At that resistance an arcing fault on a 2.4 kV
phase draws a few amperes, while the device readings carry 1% magnitude and 0.5 degree noise on currents of up to
hundreds of amperes, plus pre-to-post load drift (`shf/config.py`, `NOISE_*`, `LOAD_DRIFT_*`, `HIF_*`).

The model's features (`shf/faults.features`) are magnitudes: |I|, |I_post - I_pre|, |dI0|, |dI2|, |V|, d|V| per device.
The phase angle is dropped, so the model cannot do what a protection engineer would: subtract what leaves a zone from
what enters it.

## 2. Idea: power balance per zone

Each device can compute its own complex power per phase, S = V * conj(I), from its own voltage and current; no clock
synchronisation between devices is needed (a recloser control already does this). Between the pre-fault and the
post-fault record the change is dS. For a zone z fed by device d_z, with child zones fed by devices C(z):

    dS_res(z, phase) = dS(d_z, phase) - sum over c in C(z) of dS(c, phase)

By energy balance this equals the change of the zone's own load and losses, plus the fault's power if the fault is in
zone z. A resistive ground fault adds mostly real power on one phase. The zone's own pre-fault load,
S_load(z, phase) = S_pre(d_z, phase) - sum S_pre(c, phase), sets how large its load drift can be.

Expected limit, before the run: device noise scales with the current through the device, so zones fed by the trunk
devices near the substation will stay hard; the gain, if any, should come from zones further out.

## 3. What is run

Script `scripts/slg400_run.py`, module `shf/power_balance.py`. One run, seed and settings of the main study.

1. Fault sweep: `shf.faults.generate(zones, noise=True)` exactly as `run.py`, with `faults.features` wrapped so each row
   also gets the new columns. The wrapper only reads the two noisy snapshots the sweep already took; it draws no random
   numbers, so the faults, noise and base features are the main study's.
2. New columns (fixed here, not changed after the run):
   - per device and phase: dP, dQ (real and imaginary part of dS); 10 x 3 x 2 = 60 columns;
   - per zone and phase: dP_res, dQ_res, and dP_res / |P_load| (zone's own pre-fault real load); 10 x 3 x 3 = 90.
3. Models, same validation as the main study (5-fold GroupKFold by fault bus, so every test fault is on an unseen bus;
   same `HistGradientBoostingClassifier` settings, same 15% one-sensor dropout in training):
   - M0: the main study's 150 features (baseline, must reproduce the main study);
   - M1: M0's 150 features plus the 150 new ones;
   - M2: no training: pick the zone and phase with the largest dP_res divided by the root-sum-square of the pre-fault
     |S| of the devices around that zone (noise grows with the power through a device). No fitted constant.
   When one device is missing, every column computed from it (its own and each zone balance that uses it) is blanked,
   in training dropout and in the missing-sensor test.
4. Reported: overall accuracy; ground faults by resistance (100, 200, 400 Ω); 400 Ω by true zone; 400 Ω with and without
   an intermittent arc in the record; worst single missing sensor.

## 4. Pass criteria (set before the run)

- **C0 (must hold, else stop):** M0 reproduces the main study: same overall accuracy and same 400 Ω ground-fault accuracy
  as `results/metrics.json` (`fault_location.ml_full`) to the shown decimal. If not, the sweep is not the main study's
  and nothing else is reported as a comparison.
- **H1 pass:** M1 is right on at least 5.0 points more 400 Ω ground faults than M0, its overall accuracy is no more
  than 0.5 points below M0, and its worst single-missing-sensor accuracy no more than 1.0 point below M0's.
- **H1 partial:** gain of at least 1.0 but under 5.0 points (other two conditions as above).
- **H1 fail:** gain under 1.0 point, or either other condition broken.
- M2 is reported only; it has no bar.

The 5.0-point bar is a judgement made now: smaller gains would be hard to tell from a different random split. No
feature, setting or threshold is changed after the results are seen; a failure is reported as a failure.

## 5. Outputs

- `results/slg400/summary.json` with run record `slg400` (`shf.provenance.record`).
- Intermediate dataset `archive/generated/slg400_dataset.csv.gz` (local, not in git).

## 6. Results (2026-11-30, `results/slg400/summary.json`, run record `slg400`)

One run of `scripts/slg400_run.py` on this computer; nothing was changed after the results were seen.

- **C0 holds:** M0 gives 91.5% overall and 31.3% on 400 Ω ground faults, the main study's values, so the sweep is the
  main study's and the comparison below is on the same 11,448 faults.
- **H1: pass.** M1 (M0 plus zone power balance) is right on 41.0% of 400 Ω ground faults against 31.3% for M0, a gain of
  9.7 points (bar: 5.0). Overall accuracy rises from 91.5% to 92.9%; the worst single missing sensor (Sw4 for both)
  rises from 78.0% to 79.0%. Ground faults at 100 Ω go from 84.8% to 89.6%, at 200 Ω from 62.5% to 67.5%.
- **Where it helps and where it does not (400 Ω, by true zone):** M1 is above M0 in every zone; the largest gains are in
  Sw2 (7.3% to 25.0%), Sw3 (15.3% to 37.5%) and L68 (13.3% to 26.7%). Records with an intermittent arc stay hard: 22.1%
  to 30.1%, against 40.7% to 52.2% for a steady arc.
- **M2 (rule, no training)** is right on 36.6% of 400 Ω ground faults, above M0 without any training, and is the best of
  the three in the zones far from the substation (L77 85.5%, L61 80.0%, Sw5 76.9%), but it nearly never picks the trunk
  zone Sw1 (2.2%) and is worse overall (87.6%). This matches the limit expected in section 2: reading noise grows with
  the power through a device, so a fault of a few amperes is lost in the trunk zones and visible further out.

What this does not show: it is the same simulated feeder, noise model and fault set as the main study, so it says the
information is in the phasors the devices already measure, not that it would work on a real feeder. M1 and M2 make
different mistakes; combining them is a new idea and would need its own criteria written here before a run.

## 7. Extension to the 11 other test feeders (written 2026-11-30, before the run; owner: "run all feeders")

Script `scripts/slg400_feeders.py` (`--feeders a,b` writes parts to `archive/generated/slg400_parts/`, `--merge` writes
`results/slg400/feeders.json` with run record `slg400_feeders`).

- **Feeders and zones:** the 11 feeders of the replay study, with the same zone trees and fault buses as
  `scripts/multi_feeder_replay.py` (IEEE 34 and 37 from the transfer study's placement rule, every primary bus; the other
  nine from the benchmark's placement rule and its sampled primary buses, same seed).
- **Faults:** `shf.faults.fault_cases` on those buses (the main study's types and resistances, ground faults up to
  400 Ω), `SCENARIOS_PER_CASE` load scenarios each. Not voltage-scaled: on the 12.47 to 34.5 kV feeders a 400 Ω fault
  draws more current than on 4.16 kV, so it is a smaller challenge there; that is reported, not corrected.
- **Same difficulty as the IEEE 123 run:** per-zone loading spread and pre-to-post load drift
  (`faults.sample_load_factors`, zones from the feeder's own zone tree), the arcing model for ground faults from 100 Ω
  (`faults.sample_arc_resistance`), CT/PT bias and noise floors (`faults.sample_ct_pt_bias`, `NOISE_*_FLOOR`). This is
  harder than the benchmark's sweep, which has no drift, arcs or bias, so accuracies are not comparable with it.
- **Models, per feeder, trained and tested on that feeder** (5-fold GroupKFold by fault bus, so tested on unseen buses,
  same GBDT settings and one-sensor dropout): M0 = the main study's 15 magnitude features per device; M1 = M0 plus the
  power-balance columns of section 3; M2 = the rule with no training.
- **Criteria (set now):** a feeder is *evaluable* if it has at least 30 ground faults at 400 Ω that converged.
  On an evaluable feeder where M0 is right on fewer than 90% of 400 Ω ground faults ("room to improve"), M1 *helps* if
  it gains at least 5.0 points there without losing more than 0.5 points overall. Where M0 is already at 90% or more
  ("ceiling"), M1 must not lose more than 1.0 point at 400 Ω.
  - **H2 pass:** M1 helps on at least two thirds of the room-to-improve feeders, and no ceiling feeder breaks its bound.
  - **H2 partial:** M1 helps on at least one room-to-improve feeder and on fewer than two thirds of them.
  - **H2 fail:** otherwise. M2 is reported only.

## 8. Results of section 7 (2026-11-30, `results/slg400/feeders.json`, run record `slg400_feeders`)

All 11 feeders ran on this computer (parts in `archive/generated/slg400_parts/`); IEEE 13 ran first as a code check and
its part is the one used, nothing was changed after any result was seen. Every fault converged except on EPRI J1
(4,194 of 4,563).

**H2: fail.** Nine feeders had room to improve (M0 under 90% on 400 Ω ground faults) and on none of them did M1 gain
5.0 points; the two ceiling feeders (IEEE 34, EPRI M1) held. Per feeder, 400 Ω ground faults, M0 / M1 / M2:

| Feeder | M0 | M1 | M2 | Judgement |
|---|---|---|---|---|
| IEEE 34 | 91.0% | 91.8% | 48.7% | ceiling, holds |
| IEEE 37 | 48.5% | 48.1% | 9.0% | does not help |
| IEEE 13 | 28.7% | 24.1% | 14.9% | does not help (M1 lower) |
| EU LV | 13.9% | 14.4% | 9.6% | does not help |
| IEEE 8500 | 63.5% | 66.3% | 61.3% | does not help |
| EPRI Ckt5 | 76.7% | 76.3% | 8.9% | does not help |
| EPRI Ckt7 | 75.1% | 76.8% | 58.9% | does not help |
| EPRI Ckt24 | 85.4% | 85.8% | 61.8% | does not help |
| EPRI J1 | 81.9% | 83.5% | 63.9% | does not help |
| EPRI K1 | 84.9% | 88.6% | 21.6% | does not help |
| EPRI M1 | 93.8% | 93.5% | 73.1% | ceiling, holds |

`harness/facts.toml` (`slg400_feeders_table`) checks this table against the result file.

What follows: the 9.7-point gain on IEEE 123 (section 6) did not carry over. On the other feeders the power-balance
columns change 400 Ω accuracy by a few points either way, and the rule M2 is far below the trained models. Why IEEE 123
differs has not been checked (candidates: its zone sizes and device currents, which set the noise, and the number of
400 Ω faults per zone); any test of that needs its own criteria here first.
