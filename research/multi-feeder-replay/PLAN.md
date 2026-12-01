# Fault replay on every test feeder (plan, not run)

Status: **run 2026-11-28** (locally, all 11 feeders; results in section 7). Sections 1-6a were written before any simulation, at the
owner's request ("the Monitor must hold every feeder, not only one").

Related: [`research/multi-feeder-benchmark/PLAN.md`](../multi-feeder-benchmark/PLAN.md) (the zero-shot benchmark this
builds on), `scripts/export_control_room.py` (the IEEE 123 replay it extends).

## 1. Why

The Monitor (`/monitor/`), the Feeder lab (`/lab/`) and the model page (`/model/`) can replay faults, run the two-tier demo
and show switching orders only on IEEE 123, because only IEEE 123 has per-incident records (`docs/monitor/data.json`, 40
incidents: readings at each switch, FPI flags, model probabilities, switching orders, restoration power flows).

For the other 11 feeders the study kept aggregates only (`results/transfer/multi_feeder_benchmark.json`: accuracy by zone,
fault type, resistance, one sensor missing). The Kaggle runs (`archive/kaggle/self-healing-feeder-bench-g1..g3`) saved no
per-event records either. A replay on those feeders therefore needs a new simulation run; it cannot be assembled from what
exists. (What could be shown from existing results is already on the pages since 2026-11-28: per-zone accuracy layers and
charts for all 12 feeders.)

## 2. What the run produces, per feeder

A fixed, seeded set of incidents (the count is a decision for the owner, section 6), each with:

- fault bus, zone, type (SLG, LL, LLG, 3PH), resistance, load level, as `multi_feeder_eval.py` already samples them;
- at every measuring device of the study's placement (`devices` in the benchmark): phase currents, ΔI, I₀, phase voltages
  before and during the fault, as the IEEE 123 replay records them;
- the fixed-threshold FPI flags and the zone it blames;
- the frozen IEEE 123 GBDT and GNN zone probabilities (no retraining, no tuning on these incidents);
- isolation orders: open the devices around the predicted zone, re-close upstream;
- restoration: see the open question on tie switches (section 6). Without ties, healthy zones downstream of the faulted one
  stay dark until repair, and the page says so;
- outage steps (kW out over time) from zone kW and the study's assumed timing (`shf/config.py`, already `ASSUMPTION`).

Output: `results/feeders/replay_<feeder>.json`, one run record each (`shf.provenance.record`); an export step copies them
to `docs/monitor/replay/<feeder>.json` for the pages. IEEE 123 keeps its current file.

## 3. How (code)

1. `scripts/multi_feeder_replay.py`: reuse `multi_feeder_eval.py` (`FEEDER_SPECS`, compile, device placement, feature
   extraction, frozen models). Add per-incident recording and the isolation logic of `shf/restoration.py` generalised to the
   zone tree of any feeder.
2. Run small feeders locally (IEEE 13, 34, 37, EU LV, K1, M1); large ones (IEEE 8500, Ckt5, Ckt7, Ckt24, J1) on Kaggle, like
   the benchmark. Run time: not measured yet.
3. `scripts/export_control_room.py` (or a sibling) writes the per-feeder page files; Monitor, Lab and model page load the
   file of the feeder on screen. The two-tier demo uses one high-resistance SLG incident of that feeder (section 6).

## 4. Success criteria (set before running)

1. Every attempted incident either converges or is reported as not converged, per feeder, with counts.
2. Model accuracy on the replay incidents is reported as measured, per feeder and per method; nothing is tuned to it.
3. Each output file has a run record; `python -m shf.provenance` and `harness/check.py --tests` pass.
4. The replay accuracy is compared with the benchmark accuracy of the same feeder and the difference is written down, not
   explained away.
5. Pages label every replay value Simulated / Derived / Model / Rule, and state that no feeder is a real one.

## 5. Limits known now

- Simulation only, same as the benchmark. A replay on a test feeder is not evidence for a real feeder.
- Restoration on feeders without tie switches cannot show back-feed; inventing ties is an assumption, not data.
- The Tier-1 HIF sensor was evaluated on recorded VeHIF waveforms, not on these feeders; a two-tier demo on them shows the
  sequence, with the Tier-1 step labelled as such.

## 6a. Decisions taken (2026-11-28, owner: "Duyệt, chạy B"; defaults with the fewest assumptions)

1. **40 incidents per feeder**, as on IEEE 123; seeded (seed 0), spread over zones and fault types, drawn from the same
   sampled primary buses, fault types and resistances as the benchmark (`faults.fault_cases`), load level and noise as there.
2. **Ties: only what the OpenDSS models contain.** A normally-open switch is a switch line the model leaves disabled
   (checked 2026-11-28, print-only probe: IEEE 8500 5, Ckt5 6, Ckt7 2, M1 33; IEEE 13, EU LV, Ckt24, J1, K1 none). One counts
   as a tie when both its buses are on the drawn feeder; closing it means enabling it. No tie is invented.
3. **Restoration uses the study's own algorithm** (`shf/restoration.plan_restoration`: isolate, re-close the head, greedy tie
   pickup with a power flow per try, ANSI C84.1 Range A and emergency ratings), pointed at each feeder's zone tree through a
   device-to-line table in `shf/feeder.py`; IEEE 123 keeps its own table, so its results do not change.
4. **Run locally first**; the owner is asked before any Kaggle run.
5. The GBDT's per-zone output is a log-odds score, not a probability; pages call it a score. The 0.90 confidence threshold
   comes from IEEE 123's error analysis and is not applied to other feeders.

## 6. Decisions for the owner (before running)

1. Incidents per feeder (the IEEE 123 replay has 40).
2. Tie switches on the other feeders: none (healthy downstream load waits for repair), or use normally-open switches that
   the OpenDSS models already contain where they exist (to be checked per feeder), or add ties as a new `ASSUMPTION`.
3. Run the large feeders on Kaggle (as the benchmark did) or locally.

## 7. Results (2026-11-28, `results/feeders/replay.json`, run record `feeder_replay`)

All 11 feeders ran locally (no Kaggle). Measured on the 40 replay faults of each feeder (right zone, FPI / GBDT / GNN):

| Feeder | Converged | FPI | GBDT | GNN | Normal state passes the restoration check | Plans ending outside Range A |
|---|---|---|---|---|---|---|
| IEEE 34 | 40/40 | 55.0% | 100% | 97.5% | no (Vmin 0.923) | 5/7 |
| IEEE 37 | 40/40 | 52.5% | 60.0% | 55.0% | no (Vmin 0.935) | 4/10 |
| IEEE 13 | 40/40 | 45.0% | 97.5% | 87.5% | yes | 1/6 |
| EU LV | 40/40 | 52.5% | 92.5% | 90.0% | yes | 0/9 |
| IEEE 8500 | 40/40 | 50.0% | 100% | 97.5% | no (Vmin 0.911, 13 lines over emergency) | 12/13 |
| EPRI Ckt5 | 40/40 | 57.5% | 100% | 97.5% | no (Vmin 0.943) | 3/11 |
| EPRI Ckt7 | 40/40 | 80.0% | 100% | 97.5% | no (Vmin 0.880, 5 lines over emergency) | 17/18 |
| EPRI Ckt24 | 40/40 | 60.0% | 100% | 100% | no (Vmin 0.926) | 4/7 |
| EPRI J1 | 38/40 | 63.2% | 100% | 100% | yes | 1/9 |
| EPRI K1 | 40/40 | 57.5% | 100% | 100% | yes | 0/13 |
| EPRI M1 | 40/40 | 75.0% | 100% | 85.0% | yes | 0/3 |

The last two columns are from the section 10 re-run (2026-11-30), where every zone and the normal state start from a
freshly compiled circuit; `harness/facts.toml` (`replay_plan_table`) checks them against `results/feeders/replay.json`.
The first run (28/11) measured the normal state on the circuit left by the fault runs and had IEEE 34 Vmin 0.919,
IEEE 8500 Vmin 0.921 and Vmax 1.057, EPRI Ckt24 Vmin 0.939 and Vmax 1.052, and EPRI J1 4/9 plans outside Range A
(git history of `replay.json`). Pass/fail of the normal state is the same in both runs.

Against section 4: (1) met: every fault converged or is reported as not converged (J1: 2 of 40 did not). (2) met: measured,
nothing tuned. (3) met: one run record, provenance 29 manifests / 69 files pass. (4) The replay sets are small (40 faults)
and drawn from the same sampled buses as the benchmark; they agree in direction with the benchmark (GBDT above FPI on every
feeder, IEEE 37 the weakest) and are not a replacement for it. (5) pages label the replay Simulated.

Not as planned or worth knowing:
- Ties: only IEEE 8500 has a usable normally-open switch (between zones D2 and D9); every power flow that tried it failed
  the check, so no plan on any of the 11 feeders closes a tie. Healthy zones downstream of a fault stay dark until repair.
- 6 of the 11 published models (IEEE 34, 37, 8500, EPRI Ckt5, Ckt7, Ckt24) are already outside ANSI C84.1 Range A (or over an emergency rating) in their normal state
  at nominal load, measured with the study's own check. Their restoration plans inherit it; the study's algorithm checks
  voltage only when it closes a tie, not when it re-closes the head. The criterion was not relaxed; that would be a method
  change for the owner to decide.
- Restoration plans of IEEE 123 depend on the circuit state when they are computed: recomputed from a freshly loaded
  circuit, 4 of its 10 zones differ from `results/switching_orders.md` (same result with the code before and after this
  change), found while checking that this change leaves IEEE 123 untouched. Not fixed here.

Correction (2026-11-29): the count above was first written as 7 of 11 and three Vmin values (IEEE 34, IEEE 8500,
EPRI Ckt24) did not match `results/feeders/replay.json`; both are now read from that file (`base_case` per feeder).
Re-checked the IEEE 123 state dependence the same day on a freshly loaded circuit: computing the ten plans one after
another as `run.py` does gives the recorded plans (0 of 10 differ); reloading the circuit before every zone changes
2 of 10 (L13 also restores Sw3 through tie Sw7; Sw3 restores L45 through Sw7) and the final voltages of several zones.

## 8. Restoration rule "no worse than normal" (decided 2026-11-29, before the run)

Owner's decision ("Không làm xấu đi"): on the 11 replay feeders a tie may close when the restored feeder is no worse
than the same feeder in its normal state, instead of the absolute Range A rule that 6 of them fail before any fault.

**Rule.** Normal state = the feeder at nominal load, every device closed, no fault, solved with controls on (the same
power flow as `base_case`). A power-flow check during restoration passes when it converges and

- every node of an energized zone has V >= min(0.95, V_normal(node)) - V_TOL and V <= max(1.05, V_normal(node)) + V_TOL;
- every line carries I <= max(I_emergency, I_normal(line)): a line already over its emergency rating in the normal
  state may not carry more than it did.

`V_TOL` is the study's existing numerical tolerance (`shf/config.py`). IEEE 123 (the main study, `run.py`) keeps the
absolute rule; its normal state is inside Range A, so the two rules are the same there and it is not re-run.

**Checks set before the run.**
1. On the 5 feeders whose normal state passes the absolute rule (IEEE 13, EU LV, EPRI J1, K1, M1) the new rule is
   the same rule, so their plans must come out identical to the previous run; any difference is a bug.
2. The fault incidents (readings, FPI flags, model scores) do not depend on restoration and must be identical too.
3. Whatever the 6 other feeders give is reported as measured, including no change. Only IEEE 8500 has a usable tie,
   so a change is possible only there.
4. `replay.json` records which rule each plan used; `base_case` and the per-plan final Vmin/Vmax stay as they are
   (absolute numbers), so a page can still say the plan ends outside Range A.

**Result (2026-11-29, re-run of `scripts/multi_feeder_replay.py` + `--merge`, run record `feeder_replay`).**
1. Met: on IEEE 13, EU LV, EPRI J1, K1 and M1 every plan is identical to the previous run.
2. Met: the incidents of all 11 feeders are identical.
3. No plan changed on the 6 feeders whose normal state fails Range A. IEEE 8500, the only feeder with a usable tie
   (between zones D2 and D9), still rejects every tie trial: a read-only diagnostic of its 29 trials found
   hundreds to thousands of nodes below their own normal voltage (and below 0.95) and lines over their limit in each,
   and one node at 0 pu in at least one trial, so part of an energized zone was not fed at all. That last point may be
   a modelling issue of the tie path; not investigated further.
4. Met: `replay.json` carries `restoration_rule: no_worse_than_normal`; `base_case` and final Vmin/Vmax are unchanged.
So the rule change does not change any outcome on these feeders; the pages now state the rule that was applied.

## 9. IEEE 123 restoration from the normal state (decided 2026-11-29, before the run)

Owner's decision ("Sửa và chạy lại"): every fault zone's restoration plan starts from the same normal state, as a
real fault does, instead of inheriting regulator and switch states from the zone computed before it.

**Change.** `run.py` (step 6) and `shf/hourly.py` (every zone at every load level) reload the circuit and set the
normal configuration before each zone's plan, through one helper in `shf/restoration.py`. The fault sweep is reused
(`python run.py --reuse-dataset`), then `scripts/error_analysis.py`, `scripts/export_control_room.py`,
`scripts/hourly_restoration.py`, `scripts/build_study_site.py`, `python -m shf.dashboard` and the AutoCAD one-line
export follow. `shf/scada.py` (the Wokwi/MQTT demo path, no result file) is not changed in this step.

**Checks set before the run.**
1. Fault location does not use restoration: the accuracies in `results/metrics.json` (`fault_location`) must not
   change; any change is reported, not tuned away.
2. The ten plans must match the read-only check of 2026-11-29 (circuit reloaded before every zone): L13 closes Sw7
   and restores L45 and Sw3; Sw3 closes Sw7 and restores L45; the other eight keep their recorded ties and zones.
3. Every final plan stays within 0.95–1.05 pu, under emergency ratings and radial.
4. The hourly study at peak load matches `restoration.csv` (health check `fresh`).
5. The headline restoration numbers (kW brought back by ties, kW-minutes cut) are reported as they come out, and the
   prose is rewritten from the new results.

**Result (2026-11-29, `python run.py --reuse-dataset` 323 s, then the steps above; run records `run`,
`error_analysis`, `hourly_restoration` and the one-line export).**
1. Met: fault-location accuracies unchanged (ML 91.5%, magnitudes only 80.2%, FPI 52.5%; SLG by resistance identical).
2. Met: the ten plans are exactly the read-only check: L13 closes Sw7 and restores L45 and Sw3 (kW-minute cut 56.1% ->
   69.6%), Sw3 closes Sw7 and restores L45 (49.1% -> 77.8%); the other eight keep their ties, zones and cuts; final
   voltages of several zones moved (all printed in `results/restoration.csv`).
3. Met: every final plan within 0.95–1.05 pu, no overload, radial.
4. Met: the hourly study at peak load matches `restoration.csv` (health check `fresh`).
5. Headline numbers: load restored by ties 2,670 -> 3,425 kW of 7,175 kW; line-length-weighted kW-minute cut
   50.7% -> 55.7%; candidate pickups rejected at peak 22 of 30 -> 20 of 29, all on undervoltage (the 2 overvoltage
   rejections are gone); hourly year mean 44.0% -> 50.6% (held 6 h 42.1% -> 50.1%); hours on load levels with a
   state above 1.05 pu 74 -> 13; the L13 and Sw3 decisions no longer switch on and off between load levels
   (18 and 13 changes before, 0 now). Prose in README and `docs/vi/` rewritten from these results.


## 10. Replay restoration from the normal state, per zone (decided 2026-11-30, before the run)

Owner's decision ("ABCD làm hết"): the 11 replay feeders get the same fix IEEE 123 got in section 9. Until now
`scripts/multi_feeder_replay.py` took the normal-state snapshot (`base_case`, and the `normal` reference of the section 8
rule) after the 40 fault simulations, and between zones only reset the switches (`restoration.reset`), so regulator taps
and capacitor states left by the faults and by the zone computed before could carry over.

**Change.** Recompile the feeder (same compile as at the start), set the load level to nominal and the normal switch
configuration, and solve, (1) before the `base_case` check and the `normal` snapshot and (2) before every zone's plan.
The fault simulations, readings and model scores come before restoration and do not use it.

**Checks set before the run.**
1. Incidents unchanged: for every feeder the `incidents` list (readings, FPI, GBDT/GNN scores) and
   `accuracy_on_replay` are identical to the run before this change (copy kept in the session scratchpad); any
   difference is reported.
2. For every plan, compare with the run before: ties closed, zones restored by a tie, zones dark until repair, kW dark,
   kW-minutes, final Vmin/Vmax, power flows run/rejected. Every difference is reported per feeder, none is tuned away.
3. `base_case` (normal-state check) is reported before and after for every feeder.
4. One run record (`feeder_replay`), `python -m shf.provenance` and `harness/check.py --tests` pass; `NUMBERS.md`
   regenerated; pages read the new file through `scripts/build_study_site.py`.

**Result (2026-11-30, `python scripts/multi_feeder_replay.py` 57 s, then `--merge`; run record `feeder_replay`).**
Compared with the run before this change (copy of the previous `results/feeders/replay.json`):
1. Met: on all 11 feeders the `incidents` list and `accuracy_on_replay` are identical.
2. Ties closed, zones restored by a tie, zones dark until repair, kW dark and kW-minutes: identical for every plan on
   all 11 feeders. Final Vmin/Vmax moved on 6 feeders (plans changed / plans): IEEE 34 3/7, IEEE 13 1/6, IEEE 8500 9/13,
   EPRI Ckt24 6/7, EPRI J1 8/9, EPRI K1 10/13; unchanged on IEEE 37, EU LV, Ckt5, Ckt7, M1. The final-state check flipped
   in 10 plans: IEEE 34 D6, D7 pass -> fail; IEEE 8500 D3 the final check now passes (25 of 26 rejected, was 26 of 26;
   no tie trial passes); EPRI Ckt24 D3, D4, D6, D7 and EPRI J1 D5, D7, D9 fail -> pass. Every value is in the result file.
3. Normal-state check: pass/fail unchanged on all 11 feeders; its voltage range moved on IEEE 34, IEEE 13, IEEE 8500,
   EPRI Ckt24, EPRI J1 and EPRI K1 (now taken from a freshly compiled circuit instead of after the fault runs).
4. Met: provenance passes; `scripts/export_feeder_onelines.py --register` re-exported the 11 one-lines (their input
   fingerprint includes `replay.json`; drawn ties unchanged); `NUMBERS.md` regenerated; `harness/check.py --tests`
   307 passed, 0 failed.
