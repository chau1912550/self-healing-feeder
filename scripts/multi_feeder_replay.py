"""Per-incident fault replay on the other test feeders (research/multi-feeder-replay/PLAN.md).

For each feeder: 40 seeded fault incidents on the benchmark's sampled primary buses (same fault types, resistances,
load spread and measurement noise as scripts/multi_feeder_eval.py), and for each one the readings at every measuring
device before and during the fault, the fixed-threshold FPI flags, and the frozen IEEE 123 GBDT and GNN zone scores
(no retraining, no tuning). For each zone: the isolation and restoration plan of shf/restoration.plan_restoration,
the study's own algorithm (isolate, re-close the head, close a tie only when a power flow keeps every energized node in
ANSI C84.1 Range A and every line under its emergency rating), pointed at this feeder's zone tree through
feeder.use_network(). Ties are only the normally-open switches the OpenDSS model contains (switch lines it leaves
disabled) with both ends on the drawn feeder; none is invented.

    python scripts/multi_feeder_replay.py --feeders ieee13,eu_lv        # parts -> archive/generated/replay_parts/
    python scripts/multi_feeder_replay.py --merge                       # parts -> results/feeders/replay.json (+ run record)

Simulation only: OpenDSS models of public test feeders, not field data.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import opendssdirect as dss
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from shf import config, faults, feeder, provenance, restoration, topology, transfer, transfer_models as tm  # noqa: E402
import multi_feeder_eval as mfe  # noqa: E402

N_INCIDENTS = 40
SEED = 0
PARTS = config.GENERATED / "replay_parts"
OUT = config.RESULTS / "feeders" / "replay.json"
ORDER = ["ieee34", "ieee37", "ieee13", "eu_lv", "ieee8500", "epri_ckt5", "epri_ckt7", "epri_ckt24", "epri_j1", "epri_k1", "epri_m1"]


def _r(x: float, n: int) -> float:
    return round(float(x), n)


def _load_kw_by_bus() -> tuple[dict[str, float], dict[str, int]]:
    kw, cnt = {}, {}
    for ln in dss.Loads.AllNames():
        dss.Loads.Name(ln)
        dss.Circuit.SetActiveElement(f"Load.{ln}")
        if not dss.CktElement.Enabled():
            continue
        b = mfe._bus_name(dss.CktElement.BusNames()[0])
        kw[b] = kw.get(b, 0.0) + float(dss.Loads.kW())
        cnt[b] = cnt.get(b, 0) + 1
    return kw, cnt


def _ties(bus_zone: dict[str, str]) -> dict[str, dict]:
    """Normally-open switches of the model: switch lines left disabled, both buses on the drawn feeder, two zones."""
    out = {}
    for n in dss.Lines.AllNames():
        dss.Circuit.SetActiveElement(f"Line.{n}")
        if dss.CktElement.Enabled():
            continue
        dss.Lines.Name(n)
        try:
            if not dss.Lines.IsSwitch():
                continue
        except Exception:
            continue
        b1, b2 = mfe._bus_name(dss.Lines.Bus1()), mfe._bus_name(dss.Lines.Bus2())
        z1, z2 = bus_zone.get(b1), bus_zone.get(b2)
        if z1 and z2 and z1 != z2:
            out[f"T_{n}"] = {"line": n, "bus1": b1, "bus2": b2, "zone1": z1, "zone2": z2}
    return out


def _pick_cases(cases: list[dict], bus_zone: dict[str, str], rng: np.random.Generator) -> list[dict]:
    """N_INCIDENTS cases spread over zones (round robin over zones, random order inside each zone)."""
    by_zone: dict[str, list[dict]] = {}
    for c in cases:
        by_zone.setdefault(bus_zone[c["bus"]], []).append(c)
    for z in by_zone:
        idx = rng.permutation(len(by_zone[z]))
        by_zone[z] = [by_zone[z][i] for i in idx]
    out, k = [], 0
    zones = sorted(by_zone)
    while len(out) < N_INCIDENTS and any(by_zone.values()):
        z = zones[k % len(zones)]
        if by_zone[z]:
            out.append(by_zone[z].pop())
        k += 1
    return out


def _meas(pre: dict, post: dict) -> dict:
    ia, ib, ic = np.abs(post["i"])
    da, db, dc = np.abs(post["i"] - pre["i"])
    va, vb, vc = np.abs(post["v"])
    pa, pb, pc = np.abs(pre["v"])
    return {"Ia": _r(ia, 1), "Ib": _r(ib, 1), "Ic": _r(ic, 1), "I0": _r(abs(post["i0"]), 1),
            "dIa": _r(da, 1), "dIb": _r(db, 1), "dIc": _r(dc, 1),
            "Va": _r(va, 4), "Vb": _r(vb, 4), "Vc": _r(vc, 4), "Vapre": _r(pa, 4), "Vbpre": _r(pb, 4), "Vcpre": _r(pc, 4),
            "dVa": _r(va - pa, 4), "dVb": _r(vb - pb, 4), "dVc": _r(vc - pc, 4)}


def replay_one(name: str, base_gbdt, base_gnn) -> dict:
    t0 = time.time()
    if name in transfer.FEEDERS:                 # IEEE 34 and 37: the reference feeders of the transfer study
        transfer.load_feeder(name)
        g = transfer.bus_graph()
        grid = transfer.placement_rule(name)
        label, freq = {"ieee34": "IEEE 34-bus", "ieee37": "IEEE 37-bus"}.get(name, name), float(dss.Solution.Frequency())
        head_kv_ll = mfe._bus_kv_ll(feeder.device_measurement(grid.line[grid.devices[0]])["bus"])
        sampled = grid.members                   # these feeders are small: every primary bus, as in their dataset
    else:
        spec = mfe.FEEDER_SPECS[name]
        label = spec["label"]
        conv, root, freq, tot_kw = mfe._compile_feeder(spec)
        if not conv:
            return {"feeder": name, "status": "non_converged_base_case"}
        g = mfe._energized_graph()
        grid, _ = mfe._general_placement_rule(name, g, root)
        head_m = feeder.device_measurement(grid.line[grid.devices[0]])
        head_kv_ll = mfe._bus_kv_ll(head_m["bus"])
        sampled, _ = mfe._select_primary_buses(grid, head_kv_ll, spec["max_buses"], SEED)
    bus_zone = grid.bus_zone
    kw_bus, cnt_bus = _load_kw_by_bus()
    zkw = {z: sum(kw_bus.get(b, 0.0) for b in grid.members[z]) for z in grid.devices}
    zlp = {z: sum(cnt_bus.get(b, 0) for b in grid.members[z]) for z in grid.devices}
    ties = _ties(bus_zone)
    print(f"[{name}] {len(grid.devices)} zones, {len(ties)} ties in the model", flush=True)

    # 1. incidents
    class _Z:
        members = sampled
    rng = np.random.default_rng(SEED)
    picked = _pick_cases(faults.fault_cases(_Z), bus_zone, rng)
    base = feeder.base_loads()
    struct = transfer.structure(grid)
    index = {d: i for i, d in enumerate(grid.devices)}
    parent = np.array([index[grid.parent[d]] if grid.parent[d] else -1 for d in grid.devices], dtype=np.int64)
    first = picked[0]["bus"]
    feeder.cmd(f"New Fault.F_rep phases=1 bus1={first}.{feeder.bus_phases(first)[0]} bus2={first}.0 r=1 enabled=no")
    snap = lambda: faults._perturb({d: feeder.device_measurement(grid.line[d]) for d in grid.devices}, rng)
    rows, X, y = [], [], []
    for k, c in enumerate(picked):
        mult = float(rng.uniform(*config.LOAD_MULT_RANGE))
        spread = np.clip(rng.normal(1.0, config.LOAD_SPREAD, len(base)), 0.3, 1.7)
        feeder.scale_loads(base, spread)
        feeder.set_load_level(mult)
        feeder.cmd("Edit Fault.F_rep enabled=no")
        ok_pre = feeder.solve(controls=True)
        pre = snap()
        feeder.cmd(f"Edit Fault.F_rep {c['spec']} enabled=yes")
        ok_post = feeder.solve(controls=False)
        post = snap()
        row = {"id": f"{name.upper()}-{k + 1:03d}", "bus": c["bus"], "zone": bus_zone[c["bus"]], "ftype": c["ftype"],
               "phases": c["phases"], "r_ohm": c["r"], "load_mult": _r(mult, 3), "converged": bool(ok_pre and ok_post)}
        if row["converged"]:
            row["meas"] = {d: _meas(pre[d], post[d]) for d in grid.devices}
            X.append(transfer.node_features(grid, pre, post, struct))
            y.append(index[row["zone"]])
        rows.append(row)
    feeder.cmd("Edit Fault.F_rep enabled=no")
    feeder.scale_loads(base, np.ones(len(base)))
    feeder.set_load_level(1.0)

    # 2. FPI rule and the frozen IEEE 123 models, unchanged
    Xa = np.stack(X).astype(np.float32)
    fpi_pred = tm.fpi_predict(Xa, parent)
    phase_ratio = np.expm1(Xa[:, :, tm._PHASE_COLS]).max(axis=-1)
    ground_ratio = 3.0 * np.expm1(Xa[:, :, tm._DI0_COL])
    flags = (phase_ratio > config.FPI_PHASE_FACTOR) | (ground_ratio > config.FPI_GROUND_FACTOR)
    gb = base_gbdt.scores(Xa, parent)
    with torch.no_grad():
        gn = torch.softmax(base_gnn(torch.from_numpy(Xa), torch.from_numpy(parent)), dim=-1).numpy()
    j = 0
    for row in rows:
        if not row["converged"]:
            continue
        order_g, order_n = np.argsort(-gb[j]), np.argsort(-gn[j])
        row["fpi"] = grid.devices[fpi_pred[j]] if fpi_pred[j] >= 0 else "none"
        row["fpi_flagged"] = [d for i, d in enumerate(grid.devices) if flags[j, i]]
        row["ratios"] = {d: [_r(phase_ratio[j, i], 3) if np.isfinite(phase_ratio[j, i]) else None,
                             _r(ground_ratio[j, i], 3) if np.isfinite(ground_ratio[j, i]) else None] for i, d in enumerate(grid.devices)}
        row["gbdt_top"] = [[grid.devices[i], _r(gb[j, i], 3)] for i in order_g[:3]]
        row["gnn_top"] = [[grid.devices[i], _r(gn[j, i], 4)] for i in order_n[:3]]
        j += 1

    # 3. isolation and restoration for every zone, at nominal load, with the study's algorithm
    feeder.use_network(lines=grid.line, ties={t: v["line"] for t, v in ties.items()})
    try:
        zones = topology.Zones(graph=g, bus_zone=bus_zone, members={d: grid.members[d] for d in grid.devices},
                               parent={d: grid.parent[d] for d in grid.devices}, device_ends={},
                               tie_ends={t: (v["bus1"], v["bus2"]) for t, v in ties.items()}, kw=zkw, load_points=zlp)
        # every zone, and the normal-state snapshot, start from a freshly compiled circuit at nominal load (PLAN.md
        # section 10), so taps and capacitor states left by the fault runs or by the zone before never carry over
        def fresh() -> None:
            if name in transfer.FEEDERS:
                transfer.load_feeder(name)
            else:
                mfe._compile_feeder(mfe.FEEDER_SPECS[name])
            feeder.set_load_level(1.0)
            restoration.reset(zones)
        fresh()
        # the feeder as it normally runs (no fault, every device closed, nominal load), checked with the same rule: on
        # several published test feeders it is already outside Range A or over an emergency rating before any switching
        bc = restoration.check_power_flow(zones, set(grid.devices))
        base_case = {"ok": bool(bc["ok"]), "reasons": restoration.classify(bc), "vmin_pu": _r(bc["vmin"], 4),
                     "vmax_pu": _r(bc["vmax"], 4), "overloaded_lines": len(bc["overloads"])}
        # restoration rule "no worse than normal" (PLAN.md section 8): a tie may close when no energized node and no
        # line ends up worse than in the normal state; on a feeder whose normal state is in Range A this is the
        # study's absolute rule
        normal = restoration.normal_state()
        plans = {}
        for z in grid.devices:
            fresh()
            plan = restoration.plan_restoration(zones, z, normal=normal)
            km = restoration.kw_minutes(zones, plan)
            final = plan.checks[-1]
            dark = sorted({z} | set(plan.unserved))
            kw_dark = sum(zkw[x] for x in dark)
            plans[z] = {"steps": plan.steps, "opened": plan.opened, "closed_ties": plan.closed_ties,
                        "restored_by_tie": sorted(plan.restored_by_tie), "unserved": sorted(plan.unserved),
                        "power_flow_checks": len(plan.checks), "power_flow_rejected": sum(1 for c in plan.checks if not c["ok"]),
                        "final_vmin_pu": _r(final["vmin"], 4), "final_vmax_pu": _r(final["vmax"], 4), "radial": bool(final.get("radial")),
                        "dark_until_repair": dark, "kw_dark_until_repair": _r(kw_dark, 1),
                        "kWmin_automated": _r(km["automated"], 1), "kWmin_conventional": _r(km["conventional"], 1)}
    finally:
        feeder.use_network(None)

    conv_rows = [r for r in rows if r["converged"]]
    acc = lambda key, top: sum(1 for r in conv_rows if (r[key][0][0] if top else r[key]) == r["zone"]) / max(len(conv_rows), 1)
    return {
        "feeder": name, "label": label, "status": "replayed", "freq_hz": freq, "head_kv_ll": _r(head_kv_ll, 3),
        "seed": SEED, "zones": [{"zone": d, "parent_zone": grid.parent[d], "line": grid.line[d], "kW": _r(zkw[d], 1),
                                  "load_points": zlp[d], "buses": len(grid.members[d])} for d in grid.devices],
        "ties": ties, "fpi_rule": {"phase_factor": config.FPI_PHASE_FACTOR, "ground_factor": config.FPI_GROUND_FACTOR},
        "timing": {"automated_min": config.T_AUTOMATED_MIN, "manual_min": config.T_MANUAL_MIN, "repair_min": config.T_REPAIR_MIN},
        "limits": {"v_min_pu": config.V_MIN_PU, "v_max_pu": config.V_MAX_PU, "v_tol": config.V_TOL},
        "restoration_rule": "no_worse_than_normal",
        "base_case": base_case, "incidents_attempted": len(rows), "incidents_converged": len(conv_rows),
        "accuracy_on_replay": {"fpi": _r(acc("fpi", False), 4), "gbdt": _r(acc("gbdt_top", True), 4), "gnn": _r(acc("gnn_top", True), 4)},
        "plans": plans, "incidents": rows, "runtime_s": _r(time.time() - t0, 1),
    }


def merge() -> None:
    parts = {p.stem.replace("replay_", ""): json.loads(p.read_text(encoding="utf-8")) for p in sorted(PARTS.glob("replay_*.json"))}
    missing = [k for k in ORDER if k not in parts]
    out = {"simulation_only": True, "plan": "research/multi-feeder-replay/PLAN.md",
           "what": "Per-incident fault replay (readings at each measuring device, FPI flags, frozen IEEE 123 GBDT/GNN zone "
                   "scores) and the isolation/restoration plan of every zone, for the test feeders other than IEEE 123",
           "n_incidents_per_feeder": N_INCIDENTS, "missing_feeders": missing,
           "feeders": {k: parts[k] for k in ORDER if k in parts}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8")
    provenance.record("feeder_replay", [OUT])
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KiB): {len(out['feeders'])} feeders, missing {missing}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feeders", default="")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        merge()
        return
    torch.set_num_threads(2)
    base_gbdt, base_gnn, _ = tm.load_frozen_models()
    PARTS.mkdir(parents=True, exist_ok=True)
    for name in [s.strip() for s in a.feeders.split(",") if s.strip()] or ORDER:
        res = replay_one(name, base_gbdt, base_gnn)
        p = PARTS / f"replay_{name}.json"
        p.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        acc = res.get("accuracy_on_replay", {})
        print(f"  [{name}] {res.get('incidents_converged')}/{res.get('incidents_attempted')} converged, "
              f"FPI {acc.get('fpi')} GBDT {acc.get('gbdt')} GNN {acc.get('gnn')}, {res.get('runtime_s')} s -> {p}", flush=True)


if __name__ == "__main__":
    main()
