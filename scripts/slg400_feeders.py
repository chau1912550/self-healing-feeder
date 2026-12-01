"""Zone power balance on the 11 other test feeders (research/slg400-power-balance/PLAN.md section 7). Simulation only.

    python scripts/slg400_feeders.py --feeders ieee13,ieee34     # parts -> archive/generated/slg400_parts/
    python scripts/slg400_feeders.py --merge                     # parts -> results/slg400/feeders.json (+ run record)

Per feeder: the replay study's zone tree and fault buses, the main study's fault cases, with the IEEE 123 run's
difficulty (per-zone loading and pre-to-post drift, arcing ground faults from 100 ohm, CT/PT bias and noise floors).
Models trained and tested on each feeder, on unseen buses: M0 (15 magnitude features per device), M1 (M0 plus zone
power balance), M2 (rule, no training). The verdict applies the PLAN's criteria as written before the run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from shf import config, faults, feeder, provenance, transfer  # noqa: E402
from shf import power_balance as pb  # noqa: E402
import multi_feeder_eval as mfe  # noqa: E402
from multi_feeder_replay import ORDER, SEED  # noqa: E402

PARTS = config.GENERATED / "slg400_parts"
OUT = config.RESULTS / "slg400" / "feeders.json"


def grid_for(name: str):
    """The replay study's zone tree and fault buses for this feeder (scripts/multi_feeder_replay.replay_one)."""
    if name in transfer.FEEDERS:
        transfer.load_feeder(name)
        grid = transfer.placement_rule(name)
        return grid, grid.members
    spec = mfe.FEEDER_SPECS[name]
    conv, root, _, _ = mfe._compile_feeder(spec)
    if not conv:
        return None, None
    grid, _ = mfe._general_placement_rule(name, mfe._energized_graph(), root)
    head_kv_ll = mfe._bus_kv_ll(feeder.device_measurement(grid.line[grid.devices[0]])["bus"])
    sampled, _ = mfe._select_primary_buses(grid, head_kv_ll, spec["max_buses"], SEED)
    return grid, sampled


def run_one(name: str) -> dict:
    t0 = time.time()
    grid, sampled = grid_for(name)
    if grid is None:
        return {"feeder": name, "status": "non_converged_base_case"}
    devices = list(grid.devices)
    children = {d: [c for c in devices if grid.parent[c] == d] for d in devices}
    head_kv_ll = mfe._bus_kv_ll(feeder.device_measurement(grid.line[devices[0]])["bus"])

    class _Z:
        members = sampled

    cases = faults.fault_cases(_Z)
    rng = np.random.default_rng(SEED)
    base = feeder.base_loads()
    zidx = {d: i for i, d in enumerate(devices)}
    load_zone_idx = np.array([zidx.get(grid.bus_zone.get(b, ""), -1) for b in feeder.load_buses(base)], dtype=int)
    first = cases[0]["bus"]
    feeder.cmd(f"New Fault.F_s4 phases=1 bus1={first}.{feeder.bus_phases(first)[0]} bus2={first}.0 r=1 enabled=no")
    rows = []
    for s in range(config.SCENARIOS_PER_CASE):
        for c in cases:
            mult = float(rng.uniform(*config.LOAD_MULT_RANGE))
            f_pre, f_post = faults.sample_load_factors(load_zone_idx, len(devices), rng, realistic=True)
            feeder.scale_loads(base, f_pre)
            feeder.set_load_level(mult)
            feeder.cmd("Edit Fault.F_s4 enabled=no")
            ok_pre = feeder.solve(controls=True)
            bias = faults.sample_ct_pt_bias(devices, rng)

            def snap() -> dict:
                clean = {d: feeder.device_measurement(grid.line[d]) for d in devices}
                return faults._perturb(clean, rng, bias=bias, floor_i=config.NOISE_I_FLOOR_A, floor_v=config.NOISE_V_FLOOR_PU)

            pre = snap()
            feeder.scale_loads(base, f_post)
            arc = faults.sample_arc_resistance(c["r"], c["ftype"], rng)
            spec = f"{c['spec'].rsplit(' r=', 1)[0]} r={arc['r_eff']:.6f}" if arc["is_arcing"] else c["spec"]
            feeder.cmd(f"Edit Fault.F_s4 {spec} enabled=yes")
            ok = feeder.solve(controls=False)
            post = snap()
            row = {"bus": c["bus"], "zone": grid.bus_zone[c["bus"]], "ftype": c["ftype"], "r": c["r"],
                   "arc_duty": arc["arc_duty"], "scenario": s, "converged": bool(ok and ok_pre)}
            row.update(pb.tree_features(post, pre, devices, children))
            rows.append(row)
        print(f"  [{name}] scenario {s + 1}/{config.SCENARIOS_PER_CASE}: {len(rows)} faults, {time.time() - t0:.0f} s", flush=True)
    feeder.cmd("Edit Fault.F_s4 enabled=no")
    feeder.scale_loads(base, np.ones(len(base)))
    feeder.set_load_level(1.0)

    df = pd.DataFrame(rows)
    df.to_csv(PARTS / f"{name}.csv.gz", index=False)
    df = df[df["converged"]].reset_index(drop=True)
    m0c, newc = pb.tree_columns(devices)
    r0 = pb.tree_cross_validate(df, m0c, pb.tree_dependencies(m0c, devices, children), devices)
    r1 = pb.tree_cross_validate(df, m0c + newc, pb.tree_dependencies(m0c + newc, devices, children), devices)
    out = {"feeder": name, "status": "ok", "head_kv_ll": head_kv_ll, "zones": len(devices),
           "faults_attempted": len(rows), "faults_converged": len(df),
           "loads_in_zones_share": float((load_zone_idx >= 0).mean()),
           "M0_magnitudes": pb.tree_report(df, r0["pred"], devices, r0["missing_sensor_accuracy"]),
           "M1_with_power_balance": pb.tree_report(df, r1["pred"], devices, r1["missing_sensor_accuracy"]),
           "M2_rule_no_training": pb.tree_report(df, pb.tree_rule(df, devices, children), devices),
           "runtime_s": round(time.time() - t0, 1)}
    s0, s1 = out["M0_magnitudes"], out["M1_with_power_balance"]
    print(f"  [{name}] 400 ohm M0 {s0['slg_by_resistance'].get('400.0')} M1 {s1['slg_by_resistance'].get('400.0')} "
          f"M2 {out['M2_rule_no_training']['slg_by_resistance'].get('400.0')} (n={s0['slg400_n']}), {out['runtime_s']} s", flush=True)
    return out


def judge(f: dict) -> str:
    """PLAN section 7 criteria for one feeder, as written before the run."""
    m0, m1 = f["M0_magnitudes"], f["M1_with_power_balance"]
    if m0["slg400_n"] < 30:
        return "not evaluable (fewer than 30 converged 400-ohm ground faults)"
    a0, a1 = m0["slg_by_resistance"]["400.0"], m1["slg_by_resistance"]["400.0"]
    if a0 >= 0.90:
        return "ceiling: holds" if a1 >= a0 - 0.010 else "ceiling: broken"
    return "room: helps" if a1 - a0 >= 0.050 and m1["accuracy"] >= m0["accuracy"] - 0.005 else "room: does not help"


def merge() -> None:
    feeders = [json.loads((PARTS / f"{n}.json").read_text(encoding="utf-8")) for n in ORDER if (PARTS / f"{n}.json").exists()]
    for f in feeders:
        if f.get("status") == "ok":
            f["judgement"] = judge(f)
    room = [f for f in feeders if f.get("judgement", "").startswith("room")]
    helps = [f for f in room if f["judgement"] == "room: helps"]
    broken = [f for f in feeders if f.get("judgement") == "ceiling: broken"]
    h2 = ("pass" if room and len(helps) >= 2 * len(room) / 3 and not broken
          else "partial" if helps else "fail")
    summary = {"simulation_only": True, "plan": "research/slg400-power-balance/PLAN.md section 7",
               "feeders_expected": len(ORDER), "feeders_run": len(feeders),
               "room_to_improve": len(room), "helps": len(helps), "ceiling_broken": len(broken), "H2": h2,
               "feeders": feeders}
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    provenance.record("slg400_feeders", [OUT])
    print(f"wrote {OUT.relative_to(config.ROOT)}: H2 {h2} ({len(helps)} of {len(room)} room-to-improve feeders helped, "
          f"{len(broken)} ceiling broken)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feeders", default=",".join(ORDER))
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    PARTS.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if a.merge:
        merge()
        return
    for name in a.feeders.split(","):
        res = run_one(name)
        (PARTS / f"{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
