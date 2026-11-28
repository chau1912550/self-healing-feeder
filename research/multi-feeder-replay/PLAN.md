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
| IEEE 8500 | 40/40 | 50.0% | 100% | 97.5% | no (Vmin 0.912, 13 lines over emergency) | 12/13 |
| EPRI Ckt5 | 40/40 | 57.5% | 100% | 97.5% | no (Vmin 0.943) | 3/11 |
| EPRI Ckt7 | 40/40 | 80.0% | 100% | 97.5% | no (Vmin 0.880, 5 lines over emergency) | 17/18 |
| EPRI Ckt24 | 40/40 | 60.0% | 100% | 100% | no (Vmin 0.926) | 4/7 |
| EPRI J1 | 38/40 | 63.2% | 100% | 100% | yes | 4/9 |
| EPRI K1 | 40/40 | 57.5% | 100% | 100% | yes | 0/13 |
| EPRI M1 | 40/40 | 75.0% | 100% | 85.0% | yes | 0/3 |

Against section 4: (1) met: every fault converged or is reported as not converged (J1: 2 of 40 did not). (2) met: measured,
nothing tuned. (3) met: one run record, provenance 29 manifests / 69 files pass. (4) The replay sets are small (40 faults)
and drawn from the same sampled buses as the benchmark; they agree in direction with the benchmark (GBDT above FPI on every
feeder, IEEE 37 the weakest) and are not a replacement for it. (5) pages label the replay Simulated.

Not as planned or worth knowing:
- Ties: only IEEE 8500 has a usable normally-open switch (between zones D2 and D9); every power flow that tried it failed
  the check, so no plan on any of the 11 feeders closes a tie. Healthy zones downstream of a fault stay dark until repair.
- 7 of the 11 published models are already outside ANSI C84.1 Range A (or over an emergency rating) in their normal state
  at nominal load, measured with the study's own check. Their restoration plans inherit it; the study's algorithm checks
  voltage only when it closes a tie, not when it re-closes the head. The criterion was not relaxed; that would be a method
  change for the owner to decide.
- Restoration plans of IEEE 123 depend on the circuit state when they are computed: recomputed from a freshly loaded
  circuit, 4 of its 10 zones differ from `results/switching_orders.md` (same result with the code before and after this
  change), found while checking that this change leaves IEEE 123 untouched. Not fixed here.
