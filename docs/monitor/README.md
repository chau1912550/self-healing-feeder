# Feeder Monitor (demo)

An ISA-101 style operator screen built on this project's results: grey, with colour only for an
abnormal state, and four levels to drill down through.

| Level | Shows |
|---|---|
| 0 · All feeders | Every test feeder in one table (voltage, zones, load, simulated faults, FPI / GBDT / GNN zone accuracy, verdict), an accuracy chart, and the selected feeder in 3D |
| 1 · Overview | IEEE 123-bus: operating figures, incident queue, alarms, zone states, load out over time, how far to trust the model. Other feeders: feeder facts, the model's results on that feeder, zone table |
| 2 · Area | The feeder in 3D on a ground map drawn from the OpenDSS bus coordinates (roads along the lines, one district per zone, north up, a clickable minimap), the 2D map with the direction of supply, readings, the role's task, the two-tier demo |
| 3 · Device or zone | IEEE 123-bus: one switch (currents against its pickups, before/during values), voltage along the supply path, events, the model's location. Other feeders: one zone's structure |

Only IEEE 123-bus has replay incidents; the other feeders show their structure and their
evaluation from the study, and the page says so. The town, hills and trees in the 3D view are
illustration: the test feeders have no real location, and the coordinates are rescaled, so the map
has no units.

| Role | Task panel |
|---|---|
| Dispatcher | Switching orders with Execute; sends the zone to the engineer when the model's confidence is below 0.90 |
| Field Crew | Assigned zone, isolation points, six-step safety checklist (clearance, tags, test, grounds, patrol, repair) |
| Engineer | Top zones, FPI flags, picks the zone to isolate when confidence is below 0.90 |
| Manager | Load out, study figures; read only |

Everything is in English and Vietnamese (`shf-lang`) and follows the site theme (`shf-theme`).
`design.html` is the layout preview the owner approved; `feeder3d.js` is the 3D engine.

## 10s Two-Tier Demo, Live Wokwi MQTT & Reversed Tie Flow

- **One-click `10s Two-Tier Demo (HIF Arc → ESP32 → FLISR)`:** plays the full two-tier lifecycle in 10 seconds directly in the browser (works completely offline, no broker or backend needed):
  1. **0–2.5 s (Tier 1 Edge HIF):** displays the 15.36 kHz arcing waveform and verified C99 `504 B` `int8` Tiny MLP output (`417` parameters, `PERSIST = 3`, GCC `13.3.0` verified parity `max |p_c - p_py| = 4.77×10⁻⁷`, host latency `0.540 µs/inf` from [`hif_sensor/results/c_firmware_verify.json`](../../hif_sensor/results/c_firmware_verify.json)) paired with a high-impedance (`R >= 100 Ω`) incident from `data.json`.
  2. **2.5–4.5 s (Lockout & Location):** feeder-head recloser `Sw1` locks out and Tier-2 FLISR locates the faulted zone.
  3. **4.5–6.5 s (Isolation):** sectionalizing switches open to isolate the faulted zone.
  4. **6.5–10 s (Restoration & Reversed Flow):** `Sw1` re-closes to feed upstream zones and the planned tie (`Sw7` or `Sw9`) closes to back-feed healthy downstream zones with animated reversed power flow.
- **Live Wokwi MQTT listener (`wss://broker.hivemq.com:8884/mqtt`):** toggle **Live Wokwi MQTT** to listen directly to the simulated ESP32 panel ([`board/README.md`](../../board/README.md)) and `scripts/panel_bridge.py` using a self-contained pure-JS MQTT 3.1.1-over-WSS client (no external CDN dependency). It subscribes to `shf/shf123-demo/hif` (Tier-1 C99 HIF alerts) and `shf/shf123-demo/state` (Tier-2 FLISR frames including `flow` and `hif` metadata).
- **Directional & reversed back-feed flow animation:** the SVG feeder map computes BFS power flow from Substation `150` along energized lines during normal feed; when a tie switch (`Sw7` or `Sw9`) closes to restore a downstream island (`restored_by_tie`), it computes reversed BFS flow from the tie and highlights animated pulses/arrows with a **Reversed back-feed via tie** legend (respecting `prefers-reduced-motion`).

> **Browser & OpenDSS simulation:** Wokwi is a browser ESP32 simulator connecting through a public demo MQTT broker (`broker.hivemq.com`) for interactive demonstration. Nothing here controls energized field hardware or connects to a live utility SCADA system.

## Data & Running Locally

The 40 incidents are faults from the OpenDSS sweep (4 per zone). Their ML predictions come from
a model trained **without** the incident buses, so they are unseen-bus predictions (35 of 40
correct; fault indicators 19 of 40). Sign-in has no password and nothing here controls real
equipment.

Static site: `index.html` + `data.json`. Rebuild the data with

```
.venv\Scripts\python scripts\export_control_room.py
```

Live with the report page on GitHub Pages:
https://chau1912550.github.io/self-healing-feeder/monitor/

Run locally: `python -m http.server 5173 --directory docs/monitor`, then open http://localhost:5173.
