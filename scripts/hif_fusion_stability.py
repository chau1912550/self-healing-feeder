"""Stability check of the 11-feeder edge HIF sensor result (research/hif-fusion-feeders/PLAN.md section 8).
Simulation; only the arc current SHAPES are measured (VeHIF).

    python -u scripts/hif_fusion_stability.py --parts-in DIR1,DIR2 --feeders epri_k1,ieee13 --out DIR   # Kaggle
    python -u scripts/hif_fusion_stability.py --merge DIR1,DIR2,DIR3     # parts -> results/hif_fusion_feeders/stability.json
    python -u scripts/hif_fusion_stability.py --parts-in DIR --feeders ieee13 --splits 1 --out <scratch>   # smoke test

Re-scores M0 and E (scripts/hif_fusion_feeders.py) on the feature parts that run made, with no new simulation, over ten
splits of the buses that this script defines itself: the feeder's buses sorted by name, shuffled with numpy's legacy
RandomState(seed) for seeds 0 to 9, cut into five groups of near-equal bus count. GroupKFold is not used, because with
every bus weighted the same its split comes down to how the library breaks ties (PLAN section 8). Each split gets the
section 4 judgement with its own M0; the merge applies S1 to S3 as written before the run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402

from shf import config, model, provenance  # noqa: E402
from shf import power_balance as pb  # noqa: E402
import hif_fusion_feeders as hff  # noqa: E402
from multi_feeder_replay import ORDER  # noqa: E402

OUT = config.RESULTS / "hif_fusion_feeders" / "stability.json"
SPLITS = config.HFF_SPLITS
PULLED = config.ROOT / "archive" / "kaggle"


def bus_folds(buses: np.ndarray, seed: int, k: int = model.N_FOLDS) -> list[np.ndarray]:
    """Test-row indices of each fold. numpy keeps the legacy RandomState stream fixed, so this split is the same on
    every computer and library version."""
    uniq = np.array(sorted(set(buses.tolist())), dtype=object)
    order = np.random.RandomState(seed).permutation(len(uniq))
    return [np.flatnonzero(np.isin(buses, g)) for g in np.array_split(uniq[order], k)]


def devices_of(df: pd.DataFrame) -> list[str]:
    """Devices in the order the feature file was written (scripts/hif_fusion_feeders.py: device by device)."""
    out: list[str] = []
    for c in df.columns:
        for k in pb.MAG_KEYS:
            if c.endswith("_" + k) and c[: -len(k) - 1] not in out:
                out.append(c[: -len(k) - 1])
    return out


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def find_part(name: str, dirs: list[Path]) -> Path:
    hits = [d / f"{name}.csv.gz" for d in dirs if (d / f"{name}.csv.gz").exists()]
    if len(hits) != 1:
        raise SystemExit(f"{name}: expected one feature part in {dirs}, found {len(hits)}")
    return hits[0]


def run_one(name: str, part: Path, out: Path, splits: int) -> None:
    t0 = time.time()
    df = pd.read_csv(part)
    devices = devices_of(df)
    m0c, _ = pb.tree_columns(devices)
    edgec = [f"{d}_{k}" for d in devices for k in hff.EDGE_KEYS]
    cols = list(df.columns)
    if [c for c in cols if c.startswith("Z")] or not set(m0c + edgec) <= set(cols):
        raise SystemExit(f"{name}: {part} is not a scripts/hif_fusion_feeders.py feature part")
    none = {d: [] for d in devices}            # M0 and E columns all start with their device, so no zone columns
    dep0, depE = pb.tree_dependencies(m0c, devices, none), pb.tree_dependencies(m0c + edgec, devices, none)
    res = {"feeder": name, "input_csv": part.name, "input_csv_sha256": sha256(part), "rows": len(df),
           "zones": len(devices), "splits_planned": splits,
           "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__,
                        "pandas": pd.__version__},
           "splits": []}
    buses = df["bus"].astype(str).to_numpy()
    for seed in range(splits):
        folds = bus_folds(buses, seed)
        r0 = pb.tree_cross_validate(df, m0c, dep0, devices, seed=seed, folds=folds)
        rE = pb.tree_cross_validate(df, m0c + edgec, depE, devices, seed=seed, folds=folds)
        s = {"seed": seed, "M0_magnitudes": hff.report(df, r0, devices), "E_with_edge_sensor": hff.report(df, rE, devices)}
        s["judgement"] = hff.judge(s)
        res["splits"].append(s)
        res["runtime_s"] = round(time.time() - t0, 1)
        (out / f"{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")   # after every split
        a = lambda k: s[k]["slg_by_resistance"].get("400.0")  # noqa: E731
        print(f"  [{name}] split {seed}: 400 ohm M0 {a('M0_magnitudes'):.4f} E {a('E_with_edge_sensor'):.4f} "
              f"-> {s['judgement']} ({res['runtime_s']} s)", flush=True)


def pulled_parts(name: str) -> Path | None:
    """The newest pulled section 7 feature part of a feeder (scripts/archive.py pull folders)."""
    hits = sorted(PULLED.glob(f"shf-hif-fusion-feeders-g*/pull-*/hif_fusion_feeders_parts_*/{name}.csv.gz"),
                  key=lambda p: p.parents[1].name)
    return hits[-1] if hits else None


def summarise(f: dict) -> dict:
    """S1 and S3 for one feeder (PLAN section 8)."""
    a = lambda s, k: s[k]["slg_by_resistance"]["400.0"]  # noqa: E731
    m0 = np.array([a(s, "M0_magnitudes") for s in f["splits"]])
    e = np.array([a(s, "E_with_edge_sensor") for s in f["splits"]])
    j = [s["judgement"] for s in f["splits"]]
    helps, broken = j.count("room: helps"), j.count("ceiling: broken")
    stat = lambda v: {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()),  # noqa: E731
                      "range": float(v.max() - v.min())}
    if any(x.startswith("not evaluable") for x in j):
        s1 = "not evaluable"
    elif m0.mean() >= config.HFF_CEILING:
        s1 = "ceiling: broken" if broken >= config.HFF_CEILING_BROKEN_SPLITS else "ceiling: holds"
    else:
        s1 = ("stable help" if helps >= config.HFF_STABLE_HELP_SPLITS
              else "stable no help" if helps <= config.HFF_STABLE_NO_HELP_SPLITS else "split-dependent")
    return {"m0_400": stat(m0), "e_400": stat(e), "gain_400": stat(e - m0),
            "judgements": {x: j.count(x) for x in sorted(set(j))}, "helps_in_splits": helps,
            "ceiling_broken_in_splits": broken, "S1": s1,
            "S3_m0_range_over_5_points": bool(m0.max() - m0.min() > config.HFF_HELP_GAIN)}


def merge(dirs: list[Path]) -> None:
    feeders, versions = [], set()
    for n in ORDER:
        cands = [d for d in dirs if (d / f"{n}.json").exists()]
        if not cands:
            continue
        hit = max(cands, key=lambda d: hff._pulled_at(d, d / f"{n}.json"))
        f = json.loads((hit / f"{n}.json").read_text(encoding="utf-8"))
        if f["splits_planned"] != SPLITS or len(f["splits"]) != SPLITS:
            raise SystemExit(f"{hit / n}.json has {len(f['splits'])} of {f['splits_planned']} splits; the check needs {SPLITS}")
        src = pulled_parts(n)
        if src is None or sha256(src) != f["input_csv_sha256"]:
            raise SystemExit(f"{n}: the part was not scored on the pulled section 7 feature file ({src})")
        f["input_pulled_from"] = src.relative_to(config.ROOT).as_posix()
        versions.add(f["versions"]["sklearn"])
        f.update(summarise(f))
        feeders.append(f)
    if len(versions) != 1:
        raise SystemExit(f"parts made with different scikit-learn versions: {sorted(versions)}")
    room = [f for f in feeders if f["S1"] in ("stable help", "stable no help", "split-dependent")]
    helps = [f for f in room if f["S1"] == "stable help"]
    broken = [f for f in feeders if f["S1"] == "ceiling: broken"]
    s2 = "pass" if room and len(helps) >= 2 * len(room) / 3 and not broken else "partial" if helps else "fail"
    summary = {"simulation_only": True, "arc_shapes": "measured VeHIF recordings (shape only)",
               "plan": "research/hif-fusion-feeders/PLAN.md section 8", "splits": SPLITS,
               "split_rule": "buses sorted by name, numpy RandomState(seed).permutation, seeds 0-9, 5 near-equal groups",
               "sklearn": versions.pop(), "feeders_run": len(feeders), "room_to_improve": len(room),
               "stable_help": len(helps), "split_dependent": sum(f["S1"] == "split-dependent" for f in room),
               "ceiling_broken": len(broken), "S2": s2,
               "S3_feeders_m0_range_over_5_points": sum(f["S3_m0_range_over_5_points"] for f in feeders),
               "feeders": feeders}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    provenance.record("hif_fusion_stability", [OUT])
    print(f"wrote {OUT.relative_to(config.ROOT)}: S2 {s2} ({len(helps)} stable help of {len(room)} room-to-improve "
          f"feeders, {len(broken)} ceiling broken)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feeders", default=",".join(ORDER))
    ap.add_argument("--parts-in", default=None, help="comma-separated folders holding scripts/hif_fusion_feeders.py parts")
    ap.add_argument("--out", default=str(config.GENERATED / "hif_fusion_stability_parts"))
    ap.add_argument("--splits", type=int, default=SPLITS, help="fewer only for a smoke test; the merge needs 10")
    ap.add_argument("--merge", default=None, help="comma-separated part folders")
    a = ap.parse_args()
    if a.merge:
        merge([Path(p) for p in a.merge.split(",")])
        return
    if not a.parts_in:
        raise SystemExit("--parts-in is required")
    dirs = [Path(p) for p in a.parts_in.split(",")]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"scikit-learn {sklearn.__version__}, numpy {np.__version__}, pandas {pd.__version__}", flush=True)
    for name in a.feeders.split(","):
        run_one(name, find_part(name, dirs), out, a.splits)


if __name__ == "__main__":
    main()
