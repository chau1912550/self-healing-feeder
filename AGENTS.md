# Agent guide: self-healing-feeder

Read this before changing anything. It says what the project is, where every piece of content
comes from, the rules that keep the content correct, and how to check your work.

## Hard rule: read the project files at the start of every session

The owner works this project from several accounts and tools, and long conversations get summarised and lose
detail. The memory of the project is therefore its files, not a conversation, a summary or a plugin. **At the
start of every session, on any account or tool, before any change, any run or any number, read in this order:**

1. `HANDOFF.md` (on the owner's computer, never in git): what was done, what is in progress, what comes next,
   and the decisions waiting on the owner.
2. `NUMBERS.md`: every key number of the study with its result file, including the runs made on Kaggle
   (section 8 says where each result ran, section 9 lists every Kaggle pull and the folder holding its data,
   section 10 is the history of every number that changed and the lines that still show the old value).
   Quote numbers only from it or from the file it names.
3. `AGENTS.md` (this file): the rules.
4. `CLAUDE.md`, and `CLAUDE.local.md` where it exists (the owner's local honesty rules, kept as they are).

What each file holds, and nothing else does: numbers live in `NUMBERS.md` (generated from `results/`), rules in
`AGENTS.md`, local rules in `CLAUDE.local.md`, the work log and the next steps in `HANDOFF.md`. claude-mem or any
other memory tool may point to these files; it never replaces them, and a number in it is never quoted. If one
of the four files is missing or cannot be read, say so to the owner before doing any work.

## What the project is (and is not)

A student-scale **FLISR** study (Fault Location, Isolation and Service Restoration) on the
**IEEE 123-bus test feeder** (4.16 kV) in **OpenDSS**, by Chau Nguyen (EE student).

1. **Fault location:** given the currents and voltages that 10 reclosers/switches record, which of
   10 switching zones holds the fault? Gradient-boosted trees vs. a conventional fault-passage-indicator
   (FPI) baseline, validated with GroupKFold by fault bus (always tested on unseen buses).
2. **Restoration:** isolate the zone, re-close upstream, then close tie switches only when a power flow
   keeps voltage within ANSI C84.1 Range A (0.95–1.05 pu), lines within 125% emergency rating, and the
   feeder radial.

It is **simulation only** for the OpenDSS/LTspice feeder models and Wokwi panel, and **offline recording evaluation** for the bundled **Tier-1 Edge HIF Sensor** (`hif_sensor/`, which passes real 22 kV, 50 Hz VeHIF vegetation-fault & 53 background recordings through a simulated CT/LPF/ADC front end and simulated feeder load). No energized physical hardware test, no deployment at a utility, no real SCADA connection (MQTT has run end to end only with the simulated Wokwi panel; the TimescaleDB path has not been run). Every text must keep that clear.

The GitHub Pages site (`docs/`) is a unified **3-tab** hub built by `python -m shf.dashboard` (which also invokes `hif_sensor/scripts/build_dashboard.py`):
- `docs/index.html` — **Tier 2 · Feeder FLISR** (IEEE 123/34/37 + GNN + Restoration)
- `docs/hif-sensor/index.html` — **Tier 1 · Edge HIF Sensor (ESP32)** (LTspice CT/LPF, 50/60 Hz, VeHIF 22 kV, Phase 0/1/1.5, GCC C parity)
- `docs/monitor/` — **Interactive Monitor**: ISA-101 style operator screen, level 0 every test feeder, then overview, area (3D with a ground map from the OpenDSS bus coordinates) and device; replays the 40 IEEE 123-bus incidents, other feeders show structure and evaluation only
- `docs/lab/` — **Feeder lab**: full-screen 3D replay of the same incidents (three.js town in night / day / blueprint style: poles, glowing conductors, one building per load point that goes dark and comes back with the switching orders) with glass panels: map layers, switch readings, FPI vs model vs the reader's own pick, outage over time, voltage along the path, formulas, "Ask the study"; every value labelled Simulated / Derived / Model / Rule. Town, hills, trees and birds are illustration (the feeder has no real location)

## Map

| Path | What it is | Edit by hand? |
|---|---|---|
| `shf/config.py` | Every assumption (added switches, ampacities, noise, pickups, timing), each marked `ASSUMPTION` | Yes, then re-run |
| `shf/feeder.py`, `topology.py`, `faults.py`, `baseline.py`, `model.py`, `restoration.py` | The study, one step each (see README "How it works") | Yes, then re-run |
| `run.py` | Runs the whole study, writes `results/`, rebuilds the report | Yes |
| `shf/power_balance.py`, `scripts/slg400_run.py` | Zone power balance for high-resistance ground faults (`research/slg400-power-balance/PLAN.md`): the main study's fault sweep again with each device's complex power change and each zone's balance (what enters minus what leaves, no clock sync between devices), models M0/M1/M2 on unseen buses → `results/slg400/summary.json`; `scripts/slg400_feeders.py` the same on the 11 other feeders (parts in `archive/generated/slg400_parts/`, `--merge`) → `results/slg400/feeders.json` (NUMBERS.md 1b) | Yes, then re-run |
| `scripts/hif_fusion_feeders.py`, `notebooks/kaggle_hif_fusion_feeders.ipynb` | Edge HIF sensor on the 11 other feeders, one zone model per feeder (`research/hif-fusion-feeders/PLAN.md`): the slg400 sweep plus the frozen Tier-1 model scoring each device's residual waveform (measured VeHIF arc shapes), M0 against E (M0 + `p_hif`, `hif_alarm`) on unseen buses; runs on Kaggle in feeder groups (parts), `--merge` here → `results/hif_fusion_feeders/summary.json` | Yes, then re-run |
| `scripts/hif_fusion_stability.py`, `notebooks/kaggle_hif_fusion_stability.ipynb` | Stability check of that result (PLAN section 8): the same feature parts scored again on ten bus splits the script defines itself (seeded, the same on every library version), with the pre-registered S1 to S3; runs on Kaggle reading the three fusion kernels' outputs, `--merge` here → `results/hif_fusion_feeders/stability.json` | Yes, then re-run |
| `scripts/error_analysis.py` | Per-zone FNR/FPR, confusion pairs, confidence threshold → `results/error_analysis/` | Yes |
| `scripts/export_control_room.py` | 40 replay incidents for the Monitor and the Feeder lab → `docs/monitor/data.json` (also pre-fault voltages and, per fault zone, the outage steps behind `restoration.csv` kW-minutes, checked against it) | Yes |
| `shf/hourly.py`, `scripts/load_shape.py`, `scripts/hourly_restoration.py` | Hourly restoration study: restoration at every load level, mapped onto a year of PJM AEP load → `results/hourly/` (report section 4b) | Yes, then re-run |
| `notebooks/kaggle_hourly.ipynb` | Runs the hourly study on Kaggle with the PJM dataset attached; the raw CSV stays out of git (`data/external/`) | Yes |
| `shf/transfer.py`, `shf/transfer_models.py`, `shf/bus_locator.py`, `scripts/transfer_train.py`, `scripts/transfer_eval34.py`, `scripts/transfer_bus_stage.py`, `scripts/signal_to_load.py`, `scripts/export_feeder_maps.py`, `scripts/export_feeder_details.py` | Cross-feeder transfer study (`research/gnn-transfer/PLAN.md`): feeder-agnostic 21-feature zone-node graphs, per-node GBDT vs 2-layer `ZoneTreeGNN` trained on IEEE 123-bus and transferred zero-shot/few-shot to unseen IEEE 34-bus, plus Stage-2 3-phase Takagi reactance vs `BusGraphGNN` bus ranking → `results/transfer/` (report section 2c) | Yes, then re-run |
| `shf/active_grid.py`, `shf/active_models.py`, `scripts/active_grid_run.py`, `scripts/active_conformal_posthoc.py`, `notebooks/kaggle_active_grid.ipynb` | Active-grid GNN + Split Conformal Prediction study (`research/active-grid-gnn/PLAN.md`): 0–50% current-limited inverter DER (`Model=7`), reconfigured/closed-loop operation, SLG up to 10,000 Ω on 24.9 kV, non-fault transients (`NO_FAULT`), bidirectional edge-aware `ActiveGridGATv2`, and 90%/95% Adaptive Prediction Sets → `results/active_grid/` (report section 2c) | Yes, then re-run |
| `shf/hif_edge.py`, `shf/hif_fusion.py`, `scripts/hif_fusion_run.py`, `notebooks/kaggle_hif_fusion.ipynb` | Two-tier Edge HIF-Sensor → Graph FLISR coupling (`research/hif-fusion/PLAN.md`): feeds `(p_hif, hif_alarm)` from the frozen 504 B `int8` Tier-1 MLP into Tier-2 `PerNodeGBDT` / `ZoneTreeGNN` / `ActiveGridGATv2` + `aps_rand` → `results/hif_fusion/` (report section 2d) | Yes, then re-run |
| `hif_sensor/` (`hif/`, `circuit/`, `firmware/`, `phase15_vehif_adaptation.py`, `PLAN_PHASE15.md`, `scripts/build_dashboard.py`, `results/`, `tests/test_hif.py`) | Bundled Tier-1 Edge HIF Sensor subproject (LTspice 50/60 Hz + `R×1.2` BOM, 417-param / 504 B `int8` Tiny MLP, Phase 0 sim, Phase 1/1.5 real 22 kV VeHIF adaptation & feature ablation, GCC `13.3.0` C firmware parity, 23-file SHA-256 manifest in `hif_sensor/results/provenance/manifest.json`) | Yes, then verify |
| `scripts/multi_feeder_replay.py` | Fault replay on the 11 other test feeders (`research/multi-feeder-replay/PLAN.md`): 40 seeded faults each, readings at every measuring device, FPI flags, frozen IEEE 123 GBDT/GNN zone scores, and `shf/restoration.plan_restoration` per zone through `feeder.use_network()` (ties = disabled switches the model contains) → `results/feeders/replay.json` → `docs/study/replay.json` (`scripts/build_study_site.py` adds each plan's outage over time, checked against the recorded kW-minutes; read by the Monitor Replay tab and demo, the Lab and the model page's twelve-feeder section) | Yes, then re-run |
| `shf/cad.py`, `scripts/export_oneline_dxf.py`, `scripts/autocad_export.py` | One-line diagram DXF for AutoCAD, drawn from `results/` → `cad/feeder_oneline.dxf` (the health check fails if it is older than the results) | Code yes; the DXF is generated |
| `shf/spice.py`, `scripts/spice_run.py` | LTspice circuits written from the OpenDSS model (fault DC offset, CT/ADC front end, arcing high-impedance fault), run in batch, waveforms → `exports/spice_*.csv`, numbers → `results/spice/summary.json` | Code yes; the `.asc` files are generated |
| `shf/panel.py`, `scripts/panel_bridge.py`, `scripts/wokwi_diagram.py`, `board/` | ESP32 control panel simulated in Wokwi (lamps per switch, lockout lamp, LCD, buttons, knob, sensor-offline and switch-stuck failure switches; `restoration.plan_restoration(stuck=None)` keeps the study's plan unchanged); the study drives it over MQTT on a public test broker; `board/wokwi/diagram.json` is generated, `sketch.ino` is hand-written | Code yes; the diagram is generated |
| `shf/mechdraw.py`, `scripts/export_drawings.py` | Dimensioned A3 drawings of the six SolidWorks parts (three views, spec table, title block) drawn from the same solids → `cad/drawing_<part>.dxf`, AutoCAD → `.dwg`, `exports/drawing_<part>.pdf/.png`; fresh PDFs are copied to `docs/drawings/` and linked from the 3D view | Code yes; the drawings are generated |
| `shf/mech.py`, `scripts/solidworks_build.py` | Six generic equipment parts (recloser, auto switch, regulator, capacitor bank, pole-top transformer, substation transformer) built in SolidWorks over COM from the `*_MM` tables in `config.py` → `mech/<part>.sldprt`, `exports/<part>.glb/.step/.png`; fresh `.glb` files are copied to `docs/models/` for the 3D view | Code yes; the parts are generated |
| `workflow.toml`, `cad/`, `mech/`, `spice/`, `hmi/`, `exports/` | Files made in AutoCAD, SolidWorks, LTspice and Factory IO, and their exports; `scripts/register_export.py` records a fresh export | Sources yes; `exports/registered.json` only through the script |
| `results/` | **Source of truth for every number.** `metrics.json` first | **No**, generated |
| `NUMBERS.md`, `scripts/key_numbers.py` | Every key number of the study in one file, each with its result file and key and the experiment, fault set and model it belongs to; read it before quoting a number | **No**, generated (`check.py` fails when stale) |
| `archive/`, `scripts/archive.py` | Local run archive (not in git): `generated/` intermediate datasets and model probabilities (`config.GENERATED`), `models/` trained models (`config.MODELS`), `kaggle/<kernel>/pull-<UTC>/` outputs of each pull of every Kaggle kernel (pulls before 2026-11-30 sit directly in `kaggle/<kernel>/`), never overwritten; `archive/INDEX.md` lists each run, where it ran and its SHA-256; `harness/kaggle_runs.json` (in git, append-only) lists every pull for NUMBERS.md section 9. `python scripts/archive.py pull` / `register` / `index`; `python run.py --reuse-dataset` reuses the saved fault sweep | Only through the script |
| `shf/dashboard.py` | Builds `docs/index.html` (layout, charts, checks, numbers) | Yes |
| `shf/dashboard_text.py` | All report prose: Q&A (`FAQ`), `GLOSSARY`, guide texts (`EXPLAIN`, `MODEL`), EN + VI | Yes |
| `docs/index.html` | The Tier-2 Feeder FLISR report page on GitHub Pages | **No**, built by `python -m shf.dashboard` |
| `docs/hif-sensor/` | Published Tier-1 Edge HIF Sensor tab (`index.html`, `figures/`, `data/`), built automatically by `python -m shf.dashboard` calling `hif_sensor/scripts/build_dashboard.py` | **No**, generated |
| `docs/data/` | Published copies of result files | **No**, copied by the dashboard build |
| `docs/monitor/` | Operator monitor over every test feeder (roles, incident replay, 10s two-tier demo, live Wokwi MQTT, supply direction, 3D per feeder); `index.html` and `feeder3d.js` (3D engine with the ground map and minimap) are hand-written, `data.json` generated; it also reads `docs/study/feeder_maps.json`, `feeder_details.json`, `feeder_stats.js` (per-zone counts, shared with `/lab/`), `data.js` and `docs/hif-sensor/data/`; `design.html` is the approved layout preview | `index.html`, `feeder3d.js` yes |
| `docs/lab/` | Feeder lab (`index.html`, `lab.css`, `lab.js`, `scene3d.js`, `feeders.js`, hand-written). IEEE 123 (default): fault replay from `docs/monitor/data.json`, `docs/study/data.js` and the scenery in `docs/models/lab/`; a switch's "See readings" opens a native `<dialog>` sheet with every value. `?f=<feeder>` (the other 11 test feeders, `feeders.js`): fault replay in six steps from `docs/study/replay.json` (readings sheet per device, FPI, GBDT/GNN, the study's plan, outage over time) plus structure and model evaluation from `docs/study/feeder_maps.json`, `feeder_details.json` and `data.js` (`extensions.multi_feeder`), drawn by `docs/monitor/feeder3d.js`; per-zone counts from `docs/study/feeder_stats.js`, shared with `/monitor/` | Yes |
| `mech/fusion/lab_assets.py` | Autodesk Fusion script: generic poles, buildings and trees for the Feeder lab → `mech/fusion/lab_assets.f3d`, `docs/models/lab/*.stl` + `manifest.json` (run in Fusion: Scripts and Add-Ins, or through the local Fusion MCP server; then `register_export.py fusion-lab-assets`) | Code yes; the parts are generated |
| `README.md`, `docs/vi/*.md`, `hif_sensor/{README.md, HUONG_DAN.md}` | Prose with numbers in it (`README.md` & `docs/**/*.md` checked by `harness/facts.toml`; `hif_sensor/README.md` & `HUONG_DAN.md` kept aligned with `hif_sensor/results/` and synced with the sibling `hif-sensor/` repo) | Yes |
| `harness/` | `check.py` (health check), `facts.toml` (every stated number and its source; `after` checks every copy), `plan_numbers.toml` (numbers in `research/*/PLAN.md` that no cited result file holds, each with its reason), `kaggle_runs.json` (every Kaggle pull, written by `scripts/archive.py`) and `numbers_history.json` (every changed number, written by `scripts/key_numbers.py`), both append-only | Yes (the two logs only through their scripts) |
| `config/apis.md` | Registry of outside APIs (none used today); keys live in `.env` | Yes |
| `inputs/` | New source documents the owner adds; `inputs/INDEX.md` tracks them | Index yes |

Data flow: `config.py` → `run.py` (feeder → zones → fault sweep → FPI + ML → restoration) →
`results/` → `scripts/error_analysis.py` → `results/error_analysis/` → `scripts/export_control_room.py`
→ `docs/monitor/data.json` → `python -m shf.dashboard` → `docs/index.html` + `docs/data/`.
Hourly study: `data/external/pjm/AEP_hourly.csv` (or the Kaggle input) → `scripts/load_shape.py` →
`scripts/hourly_restoration.py` → `results/hourly/` → `python -m shf.dashboard`.

## Content rules

1. **Every number comes from `results/`.** Never type a number you did not read from a result file
   or compute from one. When you add a number to prose, add it to `harness/facts.toml` too.
2. **Re-run, then rewrite.** After a code or assumption change, run the pipeline before touching prose.
   Change the text to match the results; never tune code to match the text.
3. **Say what is simulated and what is assumed.** New assumptions go in `config.py` with `ASSUMPTION`
   and in README "Assumptions and limitations".
4. **No claim beyond the evidence.** Never claim utility deployment, field validation, or live SCADA integration.
   Results on unseen buses are not results on a real feeder. The list of banned phrases is in `harness/facts.toml`.
5. **English and Vietnamese stay in step.** Every `T(en, vi)` / `TB(en, vi)` / FAQ entry has both. When
   README changes in a way a reader of `docs/vi/` would notice, update `docs/vi/module-guide.md` too. Keep
   `hif_sensor/README.md` and `hif_sensor/HUONG_DAN.md` in step with `hif_sensor/results/` (and synced with
   the sibling `hif-sensor/` repo).
6. **Sources.** A fact from an outside document (paper, standard, utility report) gets a reference in
   README "References" with a link. Don't quote long passages.
7. **Page layout.** Every page (`/`, `/model/`, `/lab/`, `/study/`, `/summary/`, `/hif-sensor/`, `/monitor/`) starts with the
   same project bar (Report, Model, Lab, Paper, Summary, HIF sensor, Monitor; current page in bold) and shares the
   warm-paper palette, EN/VI (`shf-lang`), and theme (`shf-theme`).
   `/summary/` and `/hif-sensor/` use the research-page look (Source Serif 4 headings, Source Sans 3 text,
   one blue accent, figures with captions, charts before tables, no coloured card stripes, no all-caps
   eyebrow labels, no strips of stat tiles); the Tier-2 report keeps `system-ui` until it is restyled.
   Check page copy with `.claude/skills/design-taste-frontend/scripts/copy-lint.mjs` (0 FAIL).
   `python -m shf.dashboard` builds both `docs/index.html` and `docs/hif-sensor/index.html`.
   The Tier-2 report keeps this order: header and guide → headline tiles → Run checks → sections (3D model,
   fault location, errors, restoration, zones, Q&A, glossary, data) → the SHA-256 evidence ledger for reviewers. The orange **Monitor** button in the
   top bar and the Monitor card under the tour (what it is, 3 steps, a note that it is a demo) are the main
   call to action; Explain mode is always on.
8. **Pages read the result files; nothing is copied or re-run.** Each result is produced once, by one
   script with one run record, and every page (`/`, `/model/`, `/lab/`, `/study/`, `/summary/`, `/hif-sensor/`, `/monitor/`)
   shows it by reading that file through the generated data files: `docs/data/` and `docs/index.html`
   (`python -m shf.dashboard`), `docs/study/data.js` (`scripts/build_study_site.py`),
   `docs/hif-sensor/data/` (`hif_sensor/scripts/build_dashboard.py`), `docs/monitor/data.json`
   (`scripts/export_control_room.py`). Hand-written pages bind every number with `data-v` to those files
   and type none in the HTML. When a page needs a value the data file lacks, add it to the build script
   that reads `results/`; never re-run a study for a page, never paste a copy of a number, never compute
   the same quantity a second way in page code.
9. **Every chart, map and diagram has a "How to read" box.** Next to each figure on every page sits a
   box headed "How to read the chart / map" · "Cách đọc biểu đồ / bản đồ" (class `howread`, as in the
   report and `/model/`), in EN and VI. It says what across and up mean, what each colour, size, line and
   symbol stands for, and what the reader can click or drag. Words only: no numbers (those come from the
   data files). When the figure changes with a step, a mode or a control, the box changes with it. A new
   figure without its box is not done. `harness/check.py` (`readguide`) fails on a `<figure>` without one on
   `/summary/`, `/study/` and `/hif-sensor/`; pages that draw their figures in script are checked by opening them.
   It also parses every inline script of the built pages (`scripts`), so a text edit cannot break a page.

## Before running anything

Results take long to make and are easy to make twice. Every session, on any account or tool (Claude Code,
Antigravity, the command board, Kaggle), works like this:

1. **Look first.** `NUMBERS.md` holds every key number with its source; quote from it, never from memory.
   `.venv\Scripts\python -m shf.provenance --list` lists every result in `results/`: the run
   that wrote it, when, where (this repo or Kaggle) and whether its script changed since. `archive/INDEX.md`
   lists the Kaggle runs already pulled and the intermediate data in `archive/generated/`.
2. **A result that exists is used, not made again.** Re-run a study only when its script, the `shf/` code it
   uses, `shf/config.py` or its inputs changed since that run, a health check says it is stale, or the owner
   asks. Say which of these applies before starting.
3. **One result, one script, one place.** Each result file is written by one script with one run record
   (`--list` shows which). Never write it from a second script, copy it into another folder by hand, or bring
   in a Kaggle output for a result that already has a current run here. Kaggle outputs come in only through
   `scripts/archive.py pull` or the owner's import button, with the run record written on Kaggle.
   **Where to run (owner, 2026-11-30):** a job of about 1 to 2 minutes (a code check, a smoke test) runs on the
   owner's computer; a long or heavy one (full sweeps, many feeders, training) goes straight to Kaggle without
   asking. Committing and pushing to GitHub still wait for the owner.
   **Kaggle data is kept and only added to (owner, 2026-11-30):** every pull goes into its own folder
   `archive/kaggle/<kernel>/pull-<UTC>/` and adds one entry to `harness/kaggle_runs.json` (NUMBERS.md section 9);
   nothing pulled is overwritten or deleted. Later work reads that data instead of running again. A new run is
   still made on Kaggle and pulled the same way, beside the earlier ones. **The newest data wins:** when two runs
   cover the same thing (the same kernel, run record, result file, feeder or quantity), use the newest one; an
   older one is that day's data, kept only as history (NUMBERS.md section 9 marks which pull is in use, section 10
   keeps the old values). Different experiments that measure related things stay separate, each with its label. When a re-run changes a number,
   `scripts/key_numbers.py` adds the old and new value, the runs rewritten and the guide lines still showing the
   old value to `harness/numbers_history.json` (NUMBERS.md section 10); fix those lines, then run the check.
   `harness/check.py` (`appendonly`) fails if a committed entry of either log is changed or removed.
4. **Change files in place.** No `_v2`, `_old`, `copy` or `new_` versions of scripts, pages or data: edit the
   one file and let git keep the history. Scratch files go in the session's scratchpad or `archive/`, never in
   the repo tree.
5. **Inputs stay inputs.** `data/` holds model inputs. A run that writes into it (OpenDSS appends a regulator
   trace to `data/feeder/epri_ckt24/REG_subxfmr_regulator.csv` on every ckt24 solve) leaves a change that is
   never staged.

## Corrections log (numbers found wrong, and why)

"Claude session" = written by Claude and committed under the owner's git name (commit trailer `Co-Authored-By: Claude`).
Result files were never wrong by hand: they are written only by scripts with run records. What went wrong is numbers
copied by hand into prose (plans, guides, page code), which `facts.toml` did not check outside README and `docs/`.
Since 2026-11-30 `harness/check.py` also checks plans and copies: `plannums` (every number in `research/*/PLAN.md` is in
a result file that plan cites, or listed with its reason in `harness/plan_numbers.toml`), `counts` (run records, result
files and tests wherever the guides state them) and the `after` key of a fact (every copy of a number, not only one).

| # | Number | Written | Written by (value) | Now written by (value) | Check on 2026-11-29/30 |
|---|---|---|---|---|---|
| 1 | Replay feeders outside Range A in their normal state | 28/11 | Claude session, typed into `research/multi-feeder-replay/PLAN.md` (93be88e): 7/11 | `results/feeders/replay.json` (same commit, unchanged): 6/11 | File right; PLAN, HANDOFF and a 29/11 review wrong. Fixed |
| 2 | Normal-state Vmin, IEEE 34 / 8500 / Ckt24 | 28/11 | Claude session, typed into the PLAN table (93be88e): 0.923 / 0.912 / 0.926, method not saved | `replay.json` 28/11 (circuit left by the fault runs): 0.919 / 0.921 / 0.939; after the PLAN section 10 re-run 30/11 (freshly compiled circuit): 0.923 / 0.911 / 0.926 | Two methods, both measured; the 28/11 typed values match the fresh-circuit one (method still not saved). PLAN table now bound by `facts.toml` (`replay_plan_table`) |
| 3 | IEEE 123 zones whose plan changes when the circuit is reloaded | 28/11 | Claude session, PLAN note (93be88e): 4/10, method not saved | Measured by script 29/11: 2/10; `run.py` re-run 30/11 agrees | 2/10 confirmed; 4/10 cannot be checked |
| 4 | Healthy load restored by ties, IEEE 123 | 25/11 run | `run.py`, old method (zones in a chain, inheriting regulator taps): 2,670 / 7,175 kW | `run.py` 30/11, every zone from the normal state: 3,425 / 7,175 kW | Both are what their method gives; the old method was flawed. Use the new |
| 5 | kW-minutes cut, line-length weighted | 25/11 run | `run.py`, old method: 50.7% | `run.py` 30/11: 55.7% | As row 4 |
| 6 | Hourly study, year mean restored | 21/11 run | `hourly_restoration.py`, old method: 44.0% | `hourly_restoration.py` 30/11: 50.6% | As row 4 |
| 7 | Summary Figure 6, real-arc detection before/after adaptation | 27/11 | Claude session (a441e49): 56.0% (all recordings) beside 60.2% (held-out) | 53.3% -> 60.2% (same held-out set) | Each number right; the comparison mixed two sets. Fixed |
| 8 | HIF page, filter loss at the 60 Hz Nyquist frequency | 27/11 | Claude session (a441e49): text 46.4 dB (LTspice file), chart 46.3 dB (Phase 1.5 file) | Both 46.3 dB from one file | Both in result files; one quantity from two sources. Fixed |
| 9 | "Lowest 0,85 pu" in `docs/vi/module-guide.md` | 01/11 | Claude session (79bb97e) | Removed | In no result file |
| 10 | IEEE 37 chart pass bar | 26/11 | Claude session, typed `0.8` in `docs/study/study.js` (f302fae) | `shf/config.py` -> `data.js` | Value right; typed by hand. Fixed |
| 11 | Monitor fallback count "40" | 28/11 | Claude session (93be88e) | Read from `replay.json` | Value right; typed by hand. Fixed |
| 12 | Fallbacks 2045.1 / 46.4 / 46.7 / 250 in `scripts/build_study_site.py` | 25/11 | commit 8cbb9df | Removed | Values right; typed by hand. Fixed |

Rule that follows: quote numbers from `NUMBERS.md` or the result file, never from a plan, a handoff or memory; a
number typed into page code or prose without a check is a bug even when it is right today.

## Commands

```bash
.venv\Scripts\python -m shf.provenance --list        # every result: which run wrote it, when, where, script changed since?
.venv\Scripts\python scripts\key_numbers.py           # rewrite NUMBERS.md from results/ after any run that changes a result
.venv\Scripts\python run.py                          # full study, ~6 min, rebuilds the report
.venv\Scripts\python scripts\error_analysis.py       # ~1 min, after run.py
.venv\Scripts\python scripts\slg400_run.py          # ~4 min, zone power balance for 400 Ω ground faults (own fault sweep)
.venv\Scripts\python scripts\slg400_feeders.py --feeders ieee13,ieee34  # same on other feeders (~1 to 21 min each), then --merge
.venv\Scripts\python scripts\hif_fusion_feeders.py --feeders ieee13 --quick 60 --parts <scratch>  # smoke test (<1 min); full run on Kaggle (notebooks/kaggle_hif_fusion_feeders.ipynb), then --merge <pulled part folders>
.venv\Scripts\python scripts\hif_fusion_stability.py --parts-in <pulled part folder> --feeders ieee13 --splits 1 --out <scratch>  # smoke test (~1 min); full run on Kaggle (notebooks/kaggle_hif_fusion_stability.ipynb), then --merge <pulled part folders>
.venv\Scripts\python scripts\export_control_room.py  # ~15 s, after run.py
.venv\Scripts\python scripts\load_shape.py           # hourly study: needs AEP_hourly.csv (see notebooks/kaggle_hourly.ipynb)
.venv\Scripts\python scripts\hourly_restoration.py   # ~20 s, after run.py and load_shape.py
.venv\Scripts\python scripts\export_feeder_maps.py   # ~3 s, map/3D/one-line drawing data of every test feeder -> results/feeders/
.venv\Scripts\python scripts\export_feeder_details.py # ~3 s, phases, switches, transformers, loads, capacitors, regulators, underground cables (line code ug_…) per drawn edge/bus for the 3D view -> results/feeders/feeder_details.json
.venv\Scripts\python scripts\multi_feeder_replay.py  # ~1 min, 40 simulated faults per test feeder (not IEEE 123): readings, FPI, frozen GBDT/GNN scores, restoration plan per zone -> archive/generated/replay_parts/
.venv\Scripts\python scripts\multi_feeder_replay.py --merge  # parts -> results/feeders/replay.json (+ run record); build_study_site.py copies it to docs/study/ for /monitor/
.venv\Scripts\python scripts\export_oneline_dxf.py   # ~2 s, one-line DXF for AutoCAD from results/
.venv\Scripts\python scripts\autocad_export.py --register  # ~5 s, AutoCAD saves the DWG and plots PDF + PNG (needs AutoCAD)
.venv\Scripts\python scripts\spice_run.py --register  # ~5 s, LTspice circuits from OpenDSS values -> exports/, results/spice/ (needs LTspice)
.venv\Scripts\python scripts\panel_bridge.py         # drives the Wokwi ESP32 panel over MQTT (board/README.md); --dry-run prints one incident
.venv\Scripts\python scripts\wokwi_diagram.py        # ~2 s, writes board/wokwi/diagram.json from the zone tree
.venv\Scripts\python scripts\wokwi_demo.py           # ~10 s, writes the recorded demo incidents into sketch.ino (then update the shared Wokwi project)
.venv\Scripts\python scripts\export_drawings.py --register  # ~30 s, dimensioned A3 drawings of the six parts (needs AutoCAD; --dxf-only without)
.venv\Scripts\python scripts\solidworks_build.py --part all --register  # ~8 min, SolidWorks builds the six parts, exports GLB/STEP/PNG (needs SolidWorks)
.venv\Scripts\python scripts\register_export.py <id> # after exporting from AutoCAD/SolidWorks/LTspice/Factory IO
.venv\Scripts\python -m shf.dashboard                # ~2 s, rebuild docs/index.html AND docs/hif-sensor/index.html from results/
.venv\Scripts\python -m shf.provenance               # verifies 33 Tier-2 manifests / 73 result files
.venv\Scripts\python harness\check.py --tests        # health check + 194 Tier-2 pytest tests: must end with 0 failed
pushd hif_sensor && ..\.venv\Scripts\python -m hif.provenance --verify && ..\.venv\Scripts\python -m pytest -v tests/test_hif.py && popd  # Tier-1 23-file provenance + 11 pytest tests (cwd=hif_sensor required because root pytest.ini sets testpaths=tests)
.venv\Scripts\python -m shf.apis                     # which API keys are set (never prints them)
```

Nothing above calls an outside API, so re-running costs nothing.

## Definition of done

- `.venv\Scripts\python -m shf.provenance` passes (`33` manifests, `73` files).
- `.venv\Scripts\python harness\check.py --tests` ends with **0 failed, 0 warnings** (`194` Tier-2 unit tests).
- Inside `hif_sensor/`, `..\.venv\Scripts\python -m hif.provenance --verify` passes (`23` files) and `..\.venv\Scripts\python -m pytest -v tests/test_hif.py` passes (`11 passed`).
- The page opens and works: check `docs/index.html`, `docs/hif-sensor/index.html`, `docs/lab/` and `docs/monitor/`, click a card, switch EN/VI.
- Prose says what changed in the results, not what you hoped they would show.
- Nothing from `.env`, `archive/` (intermediate data, trained models, pulled Kaggle outputs), `dist/` or `inputs/private/` is committed.
- Commit only when the owner asks. Author: the owner's GitHub no-reply address (see `git log`).

## Adding new documents

The owner drops files in `inputs/` and lists them in `inputs/INDEX.md`. To use one:
read it, write in the index what it is and which claim or section it supports, decide whether it
changes the study (then change code/config and re-run) or only the text (then edit prose and
`facts.toml`), and run the check. In Claude Code the whole routine is `/refresh`; `/audit` only reviews.
