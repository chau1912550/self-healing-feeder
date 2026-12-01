"""Edge HIF sensor (Tier 1) on the 11 other test feeders, one zone model per feeder
(research/hif-fusion-feeders/PLAN.md). Simulation; only the arc current SHAPES are measured (VeHIF).

    python -u scripts/hif_fusion_feeders.py --feeders ieee13,ieee34 --arc-bank <vehif_arc_bank.npz> --parts DIR
    python -u scripts/hif_fusion_feeders.py --merge DIR1,DIR2,...      # parts -> results/hif_fusion_feeders/summary.json
    python -u scripts/hif_fusion_feeders.py --feeders ieee13 --quick 60 --parts <scratch>   # smoke test, never results/

Per feeder: the slg400 study's sweep (scripts/slg400_feeders.py, same zone tree, faults, seed and random draws in the same
order) plus, with no random draw, one more solve (post-fault loads, fault off) and the fault current, which split each
device's residual change into fault-only and drift-only parts. Tier 1 (frozen hif_sensor/results/model_int8.npz) scores a
1-second residual-current waveform at every device (shf.hif_fusion.synthesize_event_edge, unchanged; its own seeded
stream). Tier 2, per feeder, on unseen buses: M0 (15 magnitudes per device) and E (M0 + p_hif, hif_alarm per device).
The verdict applies the PLAN's criteria as written before the run.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from shf import config, faults, feeder, provenance  # noqa: E402
from shf import hif_edge as he  # noqa: E402
from shf import hif_fusion as hf  # noqa: E402
from shf import power_balance as pb  # noqa: E402
import slg400_feeders as s4  # noqa: E402
from multi_feeder_replay import ORDER, SEED  # noqa: E402

OUT = config.RESULTS / "hif_fusion_feeders" / "summary.json"
SLG400 = config.RESULTS / "slg400" / "feeders.json"
SLG400_PARTS = config.GENERATED / "slg400_parts"
EDGE_KEYS = ("p_hif", "hif_alarm")
META = ["bus", "zone", "ftype", "r", "arc_duty", "scenario", "converged", "i_fault", "arcing"]


def run_one(name: str, model: he.EdgeModel, workers: int, quick: int | None) -> tuple[dict, pd.DataFrame]:
    t0 = time.time()
    grid, sampled = s4.grid_for(name)
    if grid is None:
        return {"feeder": name, "status": "non_converged_base_case"}, pd.DataFrame()
    devices = list(grid.devices)
    children = {d: [c for c in devices if grid.parent[c] == d] for d in devices}
    zidx = {d: i for i, d in enumerate(devices)}
    parent_idx = np.array([zidx[grid.parent[d]] if grid.parent[d] in zidx else -1 for d in devices], dtype=int)

    class _Z:
        members = sampled

    cases = faults.fault_cases(_Z)
    scenarios = config.SCENARIOS_PER_CASE
    if quick:                                     # smoke test only: evenly spaced faults, one scenario
        cases = [cases[i] for i in np.linspace(0, len(cases) - 1, min(quick, len(cases)), dtype=int)]
        scenarios = 1
    rng = np.random.default_rng(SEED)
    base = feeder.base_loads()
    load_zone_idx = np.array([zidx.get(grid.bus_zone.get(b, ""), -1) for b in feeder.load_buses(base)], dtype=int)
    first = cases[0]["bus"]
    feeder.cmd(f"New Fault.F_s4 phases=1 bus1={first}.{feeder.bus_phases(first)[0]} bus2={first}.0 r=1 enabled=no")
    rows, ir_pre_l, di_fault_l, di_drift_l, path_l = [], [], [], [], []
    for s in range(scenarios):
        for c in cases:
            # --- identical to scripts/slg400_feeders.run_one, draw for draw ---
            mult = float(rng.uniform(*config.LOAD_MULT_RANGE))
            f_pre, f_post = faults.sample_load_factors(load_zone_idx, len(devices), rng, realistic=True)
            feeder.scale_loads(base, f_pre)
            feeder.set_load_level(mult)
            feeder.cmd("Edit Fault.F_s4 enabled=no")
            ok_pre = feeder.solve(controls=True)
            bias = faults.sample_ct_pt_bias(devices, rng)
            pre_clean = {d: feeder.device_measurement(grid.line[d]) for d in devices}
            pre = faults._perturb(pre_clean, rng, bias=bias, floor_i=config.NOISE_I_FLOOR_A, floor_v=config.NOISE_V_FLOOR_PU)
            feeder.scale_loads(base, f_post)
            arc = faults.sample_arc_resistance(c["r"], c["ftype"], rng)
            spec = f"{c['spec'].rsplit(' r=', 1)[0]} r={arc['r_eff']:.6f}" if arc["is_arcing"] else c["spec"]
            # --- added, no random draw: post-fault loads with the fault off (research/hif-fusion-realistic §3) ---
            drift_clean, ok_drift = None, True
            if arc["is_arcing"]:
                ok_drift = feeder.solve(controls=False)
                drift_clean = {d: feeder.device_measurement(grid.line[d]) for d in devices}
            feeder.cmd(f"Edit Fault.F_s4 {spec} enabled=yes")
            ok = feeder.solve(controls=False)
            post_clean = {d: feeder.device_measurement(grid.line[d]) for d in devices}
            post = faults._perturb(post_clean, rng, bias=bias, floor_i=config.NOISE_I_FLOOR_A, floor_v=config.NOISE_V_FLOOR_PU)
            i_flt = hf.fault_current_rms("Fault.F_s4") if ok else 0.0
            arcing = bool(arc["is_arcing"] and drift_clean is not None and hf.is_arcing_hif(c["ftype"], float(c["r"]), i_flt))
            if arcing:
                ir_pre, di_drift = hf.extract_device_residuals(grid, pre_clean, drift_clean)
                _, di_fault = hf.extract_device_residuals(grid, drift_clean, post_clean)
            else:
                ir_pre, di_fault = hf.extract_device_residuals(grid, pre_clean, post_clean)
                di_drift = np.zeros_like(di_fault)
            zone = grid.bus_zone[c["bus"]]
            row = {"bus": c["bus"], "zone": zone, "ftype": c["ftype"], "r": c["r"], "arc_duty": arc["arc_duty"],
                   "scenario": s, "converged": bool(ok and ok_pre and ok_drift), "i_fault": float(i_flt),
                   "arcing": arcing}
            row.update(pb.tree_features(post, pre, devices, children))
            rows.append(row)
            ir_pre_l.append(ir_pre)
            di_fault_l.append(di_fault)
            di_drift_l.append(di_drift)
            path_l.append(hf.passive_arc_path_mask(parent_idx, zidx[zone]))
        print(f"  [{name}] scenario {s + 1}/{scenarios}: {len(rows)} faults, {time.time() - t0:.0f} s", flush=True)
    feeder.cmd("Edit Fault.F_s4 enabled=no")
    feeder.scale_loads(base, np.ones(len(base)))
    feeder.set_load_level(1.0)
    t_sweep = time.time() - t0

    m0c, _ = pb.tree_columns(devices)
    df = pd.DataFrame(rows)
    keep = df["converged"].to_numpy()
    df = df[keep].reset_index(drop=True)[META + m0c]
    n = len(df)
    edge, _, _ = hf._run_edge_synthesis_batch(
        np.asarray(ir_pre_l)[keep], np.asarray(di_fault_l)[keep], np.ones((n, len(devices)), dtype=bool),
        df["arcing"].to_numpy(dtype=bool), np.zeros(n, dtype=bool), [None] * n, [None] * n, model, seed=SEED,
        n_workers=workers, label=name, arc_duty=df["arc_duty"].to_numpy(dtype=float),
        di_res_drift=np.asarray(di_drift_l)[keep], arc_path_mask=np.asarray(path_l)[keep])
    t_edge = time.time() - t0 - t_sweep
    edgec = [f"{d}_{k}" for d in devices for k in EDGE_KEYS]
    df = pd.concat([df, pd.DataFrame(edge.reshape(n, -1), columns=edgec)], axis=1)
    path = np.asarray(path_l)[keep]

    r0 = pb.tree_cross_validate(df, m0c, pb.tree_dependencies(m0c, devices, children), devices)
    rE = pb.tree_cross_validate(df, m0c + edgec, pb.tree_dependencies(m0c + edgec, devices, children), devices)
    import platform
    import sklearn
    out = {"feeder": name, "status": "ok", "quick": bool(quick), "zones": len(devices),
           "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__,
                        "pandas": pd.__version__},
           "faults_attempted": len(rows), "faults_converged": n,
           "M0_magnitudes": report(df, r0, devices), "E_with_edge_sensor": report(df, rE, devices),
           "tier1": tier1_diagnostics(df, edge, path),
           "runtime_s": {"sweep": round(t_sweep, 1), "tier1": round(t_edge, 1), "total": round(time.time() - t0, 1)}}
    a = lambda k: out[k]["slg_by_resistance"].get("400.0")  # noqa: E731
    print(f"  [{name}] 400 ohm M0 {a('M0_magnitudes')} E {a('E_with_edge_sensor')} (n={out['M0_magnitudes']['slg400_n']}), "
          f"runtime {out['runtime_s']}", flush=True)
    return out, df


def report(df: pd.DataFrame, res: dict, devices: list[str]) -> dict:
    """pb.tree_report plus the PLAN's guards: phase faults and 0.01-50 ohm ground faults."""
    out = pb.tree_report(df, res["pred"], devices, res["missing_sensor_accuracy"])
    ok = res["pred"] == df["zone"].to_numpy()
    ft = df["ftype"].to_numpy()
    r = df["r"].to_numpy(dtype=float)
    phase = np.isin(ft, ["3PH", "LL", "LLG"])
    low = (ft == "SLG") & (r <= 50.0)
    out["phase_faults"] = float(ok[phase].mean()) if phase.any() else None
    out["slg_0_01_to_50"] = float(ok[low].mean()) if low.any() else None
    return out


def tier1_diagnostics(df: pd.DataFrame, edge: np.ndarray, path: np.ndarray) -> dict:
    """What the sensor saw: which 400-ohm faults count as arcs, their current, and alarm rates on and off the path."""
    slg = (df["ftype"] == "SLG").to_numpy()
    r = df["r"].to_numpy(dtype=float)
    arcing = df["arcing"].to_numpy(dtype=bool)
    s400 = slg & (r == 400.0)
    alarm = edge[:, :, 1] > 0.5
    i400 = df.loc[s400, "i_fault"].to_numpy(dtype=float)
    rate = lambda m: float(m.mean()) if m.size else None  # noqa: E731
    return {"slg400_n": int(s400.sum()), "slg400_arcing_share": rate(arcing[s400]),
            "slg400_fault_current_A": {"median": float(np.median(i400)), "min": float(i400.min()), "max": float(i400.max())}
            if i400.size else None,
            "alarm_rate_on_path_arcing": rate(alarm[arcing][path[arcing]]),
            "alarm_rate_off_path_arcing": rate(alarm[arcing][~path[arcing]]),
            "alarm_rate_non_arcing": rate(alarm[~arcing].ravel())}


def judge(f: dict) -> str:
    """PLAN section 4, as written before the run (the bars are config.HFF_*)."""
    m0, e = f["M0_magnitudes"], f["E_with_edge_sensor"]
    if m0["slg400_n"] < config.HFF_MIN_SLG400:
        return f"not evaluable (fewer than {config.HFF_MIN_SLG400} converged 400-ohm ground faults)"
    a0, a1 = m0["slg_by_resistance"]["400.0"], e["slg_by_resistance"]["400.0"]
    g = config.HFF_GUARD_DROP
    guards = (e["accuracy"] >= m0["accuracy"] - g
              and e["phase_faults"] >= m0["phase_faults"] - g
              and e["slg_0_01_to_50"] >= m0["slg_0_01_to_50"] - g
              and e["worst_missing_sensor"]["accuracy"] >= m0["worst_missing_sensor"]["accuracy"] - config.HFF_GUARD_DEVICE_DROP)
    if a0 >= config.HFF_CEILING:
        return "ceiling: holds" if a1 >= a0 - config.HFF_CEILING_HOLD_DROP and guards else "ceiling: broken"
    return "room: helps" if a1 - a0 >= config.HFF_HELP_GAIN and guards else "room: does not help"


def c0_check(f: dict, s4f: dict, part_dir: Path) -> dict:
    """PLAN C0: same fault list and M0 within 1.0 point of the slg400 run at 400 ohm (plus, when the slg400 part is
    on this computer, the largest difference in the M0 features themselves)."""
    prev = next((x for x in s4f["feeders"] if x["feeder"] == f["feeder"]), None)
    out: dict = {"slg400_m0_400": None, "this_m0_400": f["M0_magnitudes"]["slg_by_resistance"].get("400.0")}
    if prev and prev.get("status") == "ok":
        out["slg400_m0_400"] = prev["M0_magnitudes"]["slg_by_resistance"].get("400.0")
        out["same_attempted_count"] = prev["faults_attempted"] == f["faults_attempted"]
        out["m0_400_within_1_point"] = abs(out["this_m0_400"] - out["slg400_m0_400"]) <= 0.010
    old, new = SLG400_PARTS / f"{f['feeder']}.csv.gz", part_dir / f"{f['feeder']}.csv.gz"
    if old.exists() and new.exists():
        a = pd.read_csv(old)
        a = a[a["converged"]].reset_index(drop=True)
        b = pd.read_csv(new)
        key = ["bus", "ftype", "r", "scenario"]
        out["same_converged_fault_list"] = len(a) == len(b) and bool((a[key].astype(str).values == b[key].astype(str).values).all())
        if out["same_converged_fault_list"]:
            cols = [c for c in b.columns if c in a.columns and c not in META]
            out["m0_feature_max_abs_diff"] = float(np.nanmax(np.abs(a[cols].to_numpy(float) - b[cols].to_numpy(float))))
    return out


def _pulled_at(d: Path, part: Path) -> str:
    """When this part arrived: the pull-<UTC> folder it sits in (scripts/archive.py), else the file's time."""
    for p in [d, *d.parents]:
        if p.name.startswith("pull-"):
            return p.name[len("pull-"):]
    return time.strftime("%Y%m%d-%H%M%SZ", time.gmtime(part.stat().st_mtime))


def merge(dirs: list[Path]) -> None:
    """The newest data wins (owner, 2026-11-30): when several folders hold a part for the same feeder, the part from
    the newest pull is used; the others stay where they are as history."""
    s4f = json.loads(SLG400.read_text(encoding="utf-8"))
    feeders = []
    for n in ORDER:
        cands = [d for d in dirs if (d / f"{n}.json").exists()]
        if not cands:
            continue
        hit = max(cands, key=lambda d: _pulled_at(d, d / f"{n}.json"))
        if len(cands) > 1:
            print(f"  {n}: {len(cands)} parts, using the newest ({hit})")
        f = json.loads((hit / f"{n}.json").read_text(encoding="utf-8"))
        if f.get("quick"):
            raise SystemExit(f"{hit / n}.json is a smoke-test part; it never goes into results/")
        if f.get("status") == "ok":
            f["judgement"] = judge(f)
            f["C0"] = c0_check(f, s4f, hit)
        feeders.append(f)
    room = [f for f in feeders if f.get("judgement", "").startswith("room")]
    helps = [f for f in room if f["judgement"] == "room: helps"]
    broken = [f for f in feeders if f.get("judgement") == "ceiling: broken"]
    f1 = "pass" if room and len(helps) >= 2 * len(room) / 3 and not broken else "partial" if helps else "fail"
    summary = {"simulation_only": True, "arc_shapes": "measured VeHIF recordings (shape only)",
               "plan": "research/hif-fusion-feeders/PLAN.md", "tier1_model_sha256": he.FROZEN_MODEL_SHA256,
               "feeders_expected": len(ORDER), "feeders_run": len(feeders), "room_to_improve": len(room),
               "helps": len(helps), "ceiling_broken": len(broken), "F1": f1, "feeders": feeders}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    provenance.record("hif_fusion_feeders", [OUT])
    print(f"wrote {OUT.relative_to(config.ROOT)}: F1 {f1} ({len(helps)} of {len(room)} room-to-improve feeders helped, "
          f"{len(broken)} ceiling broken)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feeders", default=",".join(ORDER))
    ap.add_argument("--parts", default=str(config.GENERATED / "hif_fusion_feeders_parts"))
    ap.add_argument("--arc-bank", default=None, help="vehif_arc_bank.npz (scripts/build_vehif_arc_bank.py); required for a real run")
    ap.add_argument("--model-npz", default=None)
    ap.add_argument("--workers", type=int, default=0, help="Tier-1 processes (0 = all CPUs)")
    ap.add_argument("--quick", type=int, default=None, help="smoke test: N evenly spaced faults, one scenario")
    ap.add_argument("--merge", default=None, help="comma-separated part folders")
    a = ap.parse_args()
    if a.merge:
        merge([Path(p) for p in a.merge.split(",")])
        return
    if a.arc_bank:
        os.environ["SHF_ARC_BANK"] = str(Path(a.arc_bank).resolve())
        print(f"real VeHIF arc shapes: {a.arc_bank} ({len(hf.arc_bank())} recordings)", flush=True)
    elif not a.quick:
        raise SystemExit("a real run needs --arc-bank (research/hif-fusion-feeders/PLAN.md section 3.2)")
    path = he.find_model_npz(a.model_npz)
    model = he.load_model_npz(path)
    if model.sha256 != he.FROZEN_MODEL_SHA256:
        raise SystemExit(f"Tier-1 model {path} has SHA-256 {model.sha256}, expected {he.FROZEN_MODEL_SHA256}")
    workers = a.workers or max(1, os.cpu_count() or 1)
    parts = Path(a.parts)
    parts.mkdir(parents=True, exist_ok=True)
    for name in a.feeders.split(","):
        res, df = run_one(name, model, workers, a.quick)
        (parts / f"{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        if len(df):
            df.to_csv(parts / f"{name}.csv.gz", index=False)


if __name__ == "__main__":
    main()
