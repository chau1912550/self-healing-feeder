"""Zone power balance for 400-ohm ground faults on IEEE 123-bus (research/slg400-power-balance/PLAN.md). Simulation only.

    python scripts/slg400_run.py      # about 10 min: the main study's fault sweep again, then three models

Runs the main study's fault sweep (same seed, noise, load drift and arcs as run.py) with each record also giving the
zone power balance columns, then compares, on unseen buses (5-fold GroupKFold by fault bus):
  M0  the main study's 150 features (must reproduce results/metrics.json, criterion C0)
  M1  M0 plus the 150 power-balance columns
  M2  a rule with no training: the largest normalised zone real-power balance
Writes results/slg400/summary.json (run record `slg400`) and the sweep to archive/generated/slg400_dataset.csv.gz.
The pass criteria were written in the PLAN before this ran; the verdict below applies them as written.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from shf import config, faults, feeder, model, provenance, restoration, topology  # noqa: E402
from shf import power_balance as pb  # noqa: E402

OUT = config.RESULTS / "slg400"


def pct(x: float) -> float:
    return round(100 * x, 1)


def verdict(m0: dict, m1: dict) -> dict:
    """PLAN section 4, as written before the run."""
    gain = 100 * (m1["slg_by_resistance"]["400.0"] - m0["slg_by_resistance"]["400.0"])
    overall_drop = 100 * (m0["accuracy"] - m1["accuracy"])
    worst_drop = 100 * (m0["worst_missing_sensor"]["accuracy"] - m1["worst_missing_sensor"]["accuracy"])
    side_ok = overall_drop <= 0.5 and worst_drop <= 1.0
    h1 = "pass" if gain >= 5.0 and side_ok else "partial" if gain >= 1.0 and side_ok else "fail"
    return {"slg400_gain_points": gain, "overall_drop_points": overall_drop,
            "worst_missing_drop_points": worst_drop, "H1": h1}


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    config.GENERATED.mkdir(parents=True, exist_ok=True)
    print("1) Feeder and zones (as run.py)")
    feeder.load_feeder()
    zones = topology.find_zones()
    restoration.check_power_flow(zones, set(zones.names))    # run.py solves the base case before its sweep

    print("2) Fault sweep with power-balance columns (main study seed, noise, drift, arcs)")
    base_features = faults.features

    def features(meas: dict, pre: dict) -> dict:
        # reads the two snapshots the sweep already took; draws no random numbers, so the sweep stays the main study's
        row = base_features(meas, pre)
        row.update(pb.balance_features(meas, pre, zones))
        return row

    faults.features = features
    try:
        df = faults.generate(zones, noise=True)
    finally:
        faults.features = base_features
    df.to_csv(config.GENERATED / "slg400_dataset.csv.gz", index=False)

    print("3) Models on unseen buses")
    main_m = json.loads((config.RESULTS / "metrics.json").read_text(encoding="utf-8"))["fault_location"]["ml_full"]
    base_cols = model.feature_columns(df, "full")
    all_cols = base_cols + pb.new_columns(zones)
    r0 = pb.cross_validate(df, base_cols, pb.dependencies(base_cols, zones))
    m0 = pb.report(df, r0["pred"], r0["missing_sensor_accuracy"])
    c0 = (pct(m0["accuracy"]) == pct(main_m["accuracy"])
          and pct(m0["slg_by_resistance"]["400.0"]) == pct(main_m["slg_by_resistance"]["400.0"]))
    print(f"   M0 {pct(m0['accuracy'])}% overall, {pct(m0['slg_by_resistance']['400.0'])}% at 400 ohm; "
          f"main study {pct(main_m['accuracy'])}% / {pct(main_m['slg_by_resistance']['400.0'])}%; C0 {'holds' if c0 else 'FAILS'}")
    summary = {
        "simulation_only": True,
        "plan": "research/slg400-power-balance/PLAN.md",
        "feeder": "IEEE 123-bus (OpenDSS)",
        "rows": len(df),
        "validation": f"{model.N_FOLDS}-fold GroupKFold by fault bus (unseen buses)",
        "new_columns": len(pb.new_columns(zones)),
        "main_study": {"accuracy": main_m["accuracy"], "slg400": main_m["slg_by_resistance"]["400.0"]},
        "C0_reproduces_main_study": c0,
        "M0_main_features": m0,
    }
    if c0:
        r1 = pb.cross_validate(df, all_cols, pb.dependencies(all_cols, zones))
        m1 = pb.report(df, r1["pred"], r1["missing_sensor_accuracy"])
        m2 = pb.report(df, pb.physics_rule(df, zones))
        summary.update({"M1_with_power_balance": m1, "M2_rule_no_training": m2, "verdict": verdict(m0, m1)})
        print(f"   M1 {pct(m1['accuracy'])}% overall, {pct(m1['slg_by_resistance']['400.0'])}% at 400 ohm; "
              f"M2 {pct(m2['slg_by_resistance']['400.0'])}% at 400 ohm; H1 {summary['verdict']['H1']}")
    else:
        summary["stopped"] = "C0 failed: the sweep does not reproduce the main study, so no comparison is reported"
    summary["runtime_s"] = round(time.time() - t0, 1)
    path = OUT / "summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    provenance.record("slg400", [path])
    print(f"wrote {path.relative_to(config.ROOT)} in {summary['runtime_s']} s")
    return 0 if c0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
