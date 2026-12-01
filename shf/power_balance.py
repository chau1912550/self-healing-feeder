"""Zone power balance for high-resistance ground faults (research/slg400-power-balance/PLAN.md). Simulation only.

Each device computes complex power per phase from its own voltage and current, S = V * conj(I), so no clock
synchronisation between devices is needed. The change between the pre-fault and the post-fault record, balanced over a
zone (what the feeding device sends in minus what the child devices send on), is the zone's own load and loss change
plus the fault's power when the fault is in that zone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from . import model
from .faults import DEVICES
from .topology import Zones

PH = "abc"


def device_power(m: dict) -> np.ndarray:
    """Complex power per phase seen by one device, from its own (noisy) voltage and current."""
    return np.asarray(m["v"])[:3] * np.conj(np.asarray(m["i"])[:3])


def balance_features(post: dict, pre: dict, zones: Zones) -> dict[str, float]:
    """New columns for one fault record (PLAN section 3.2), plus `aux_` columns that only the rule M2 reads."""
    assert set(zones.names) == set(DEVICES), "each zone is named by the device that feeds it"
    s_pre = {d: device_power(pre[d]) for d in DEVICES}
    ds = {d: device_power(post[d]) - s_pre[d] for d in DEVICES}
    row: dict[str, float] = {}
    for d in DEVICES:
        for k, ph in enumerate(PH):
            row[f"{d}_dP{ph}"] = float(ds[d][k].real)
            row[f"{d}_dQ{ph}"] = float(ds[d][k].imag)
            row[f"aux_{d}_S{ph}"] = float(abs(s_pre[d][k]))
    for z in zones.names:
        kids = zones.children(z)
        res = ds[z] - sum((ds[c] for c in kids), np.zeros(3, complex))
        load = s_pre[z] - sum((s_pre[c] for c in kids), np.zeros(3, complex))
        for k, ph in enumerate(PH):
            row[f"Z{z}_dPres{ph}"] = float(res[k].real)
            row[f"Z{z}_dQres{ph}"] = float(res[k].imag)
            row[f"Z{z}_dPresN{ph}"] = float(res[k].real / max(abs(load[k].real), 1e-6))
    return row


def new_columns(zones: Zones) -> list[str]:
    dev = [f"{d}_{q}{ph}" for d in DEVICES for ph in PH for q in ("dP", "dQ")]
    zon = [f"Z{z}_{q}{ph}" for z in zones.names for ph in PH for q in ("dPres", "dQres", "dPresN")]
    return dev + zon


def dependencies(cols: list[str], zones: Zones) -> dict[str, list[int]]:
    """Column indexes that go blank when a device stops reporting: its own columns and every zone balance that uses
    it (the zone it feeds and the zone it leaves)."""
    out = {}
    for d in DEVICES:
        zs = [z for z in zones.names if z == d or d in zones.children(z)]
        out[d] = [i for i, c in enumerate(cols) if c.startswith(d + "_") or any(c.startswith(f"Z{z}_") for z in zs)]
    return out


def cross_validate(df: pd.DataFrame, cols: list[str], dep: dict[str, list[int]], seed: int = 0) -> dict:
    """Same procedure and random draws as shf.model.cross_validate (5-fold GroupKFold by fault bus, 15% one-sensor
    dropout in training, every sensor missing in turn at test), with the blanking map `dep`."""
    X = df[cols].to_numpy(dtype=float)
    y = df["zone"].to_numpy()
    rng = np.random.default_rng(seed)
    oof = np.empty(len(df), dtype=object)
    hits = {d: 0 for d in DEVICES}
    for train, test in GroupKFold(n_splits=model.N_FOLDS).split(X, y, df["bus"].to_numpy()):
        Xtr = X[train].copy()
        for r in np.flatnonzero(rng.random(len(Xtr)) < model.DROPOUT_RATE):
            Xtr[r, dep[rng.choice(DEVICES)]] = np.nan
        m = model.make_model(seed).fit(Xtr, y[train])
        oof[test] = m.predict(X[test])
        for d in DEVICES:
            Xm = X[test].copy()
            Xm[:, dep[d]] = np.nan
            hits[d] += int((m.predict(Xm) == y[test]).sum())
    return {"pred": oof, "missing_sensor_accuracy": {d: h / len(df) for d, h in hits.items()}}


def physics_rule(df: pd.DataFrame, zones: Zones) -> np.ndarray:
    """M2, no training: the zone and phase with the largest real-power balance, divided by the root-sum-square of the
    pre-fault |S| of the devices around that zone (reading noise grows with the power through a device)."""
    names, scores = [], []
    for z in zones.names:
        around = [z] + zones.children(z)
        for ph in PH:
            scale = np.sqrt(sum(df[f"aux_{d}_S{ph}"].to_numpy() ** 2 for d in around))
            scores.append(df[f"Z{z}_dPres{ph}"].to_numpy() / np.maximum(scale, 1e-9))
            names.append(z)
    best = np.argmax(np.vstack(scores), axis=0)
    return np.asarray(names, dtype=object)[best]


def report(df: pd.DataFrame, pred: np.ndarray, missing: dict[str, float] | None = None) -> dict:
    """Accuracy overall, ground faults by resistance, 400-ohm ground faults by true zone and by intermittent arc."""
    ok = pred == df["zone"].to_numpy()
    slg = (df["ftype"] == "SLG").to_numpy()
    r = df["r"].to_numpy(dtype=float)
    s400 = slg & (r == 400.0)
    inter = df["arc_duty"].to_numpy(dtype=float) < 1.0
    out = {
        "accuracy": float(ok.mean()),
        "slg_by_resistance": {str(v): float(ok[slg & (r == v)].mean()) for v in sorted(set(r[slg]))},
        "slg400_n": int(s400.sum()),
        "slg400_by_zone": {z: float(ok[s400 & (df["zone"].to_numpy() == z)].mean()) for z in DEVICES},
        "slg400_intermittent": {"n": int((s400 & inter).sum()), "accuracy": float(ok[s400 & inter].mean())},
        "slg400_continuous": {"n": int((s400 & ~inter).sum()), "accuracy": float(ok[s400 & ~inter].mean())},
    }
    if missing is not None:
        worst = min(missing, key=missing.get)
        out["missing_sensor_accuracy"] = missing
        out["worst_missing_sensor"] = {"device": worst, "accuracy": missing[worst]}
    return out


# ---- any feeder's zone tree (research/slg400-power-balance/PLAN.md section 7); the functions above stay as run ----
MAG_KEYS = ["Ia", "Ib", "Ic", "dIa", "dIb", "dIc", "I0", "dI0", "dI2", "Va", "Vb", "Vc", "dVa", "dVb", "dVc"]


def tree_features(post: dict, pre: dict, devices: list[str], children: dict[str, list[str]]) -> dict[str, float]:
    """One record on any feeder: the main study's 15 magnitude features per device (as shf.faults.features), the
    power-balance columns of section 3, and the `aux_` columns the rule reads. Zones are named by their device."""
    row: dict[str, float] = {}
    s_pre = {d: device_power(pre[d]) for d in devices}
    ds = {d: device_power(post[d]) - s_pre[d] for d in devices}
    for d in devices:
        m, p = post[d], pre[d]
        for k, ph in enumerate(PH):
            row[f"{d}_I{ph}"] = abs(m["i"][k])
            row[f"{d}_dI{ph}"] = abs(m["i"][k] - p["i"][k])
            row[f"{d}_V{ph}"] = abs(m["v"][k])
            row[f"{d}_dV{ph}"] = abs(m["v"][k]) - abs(p["v"][k])
            row[f"{d}_dP{ph}"] = float(ds[d][k].real)
            row[f"{d}_dQ{ph}"] = float(ds[d][k].imag)
            row[f"aux_{d}_S{ph}"] = float(abs(s_pre[d][k]))
        row[f"{d}_I0"] = abs(m["i0"])
        row[f"{d}_dI0"] = abs(m["i0"] - p["i0"])
        row[f"{d}_dI2"] = abs(m["i2"] - p["i2"])
    for z in devices:
        res = ds[z] - sum((ds[c] for c in children[z]), np.zeros(3, complex))
        load = s_pre[z] - sum((s_pre[c] for c in children[z]), np.zeros(3, complex))
        for k, ph in enumerate(PH):
            row[f"Z{z}_dPres{ph}"] = float(res[k].real)
            row[f"Z{z}_dQres{ph}"] = float(res[k].imag)
            row[f"Z{z}_dPresN{ph}"] = float(res[k].real / max(abs(load[k].real), 1e-6))
    return row


def tree_columns(devices: list[str]) -> tuple[list[str], list[str]]:
    """(M0 columns, power-balance columns) for a feeder."""
    m0 = [f"{d}_{k}" for d in devices for k in MAG_KEYS]
    new = [f"{d}_{q}{ph}" for d in devices for ph in PH for q in ("dP", "dQ")]
    new += [f"Z{z}_{q}{ph}" for z in devices for ph in PH for q in ("dPres", "dQres", "dPresN")]
    return m0, new


def tree_dependencies(cols: list[str], devices: list[str], children: dict[str, list[str]]) -> dict[str, list[int]]:
    out = {}
    for d in devices:
        zs = [z for z in devices if z == d or d in children[z]]
        out[d] = [i for i, c in enumerate(cols) if c.startswith(d + "_") or any(c.startswith(f"Z{z}_") for z in zs)]
    return out


def tree_cross_validate(df: pd.DataFrame, cols: list[str], dep: dict[str, list[int]], devices: list[str],
                        seed: int = 0, folds: list[np.ndarray] | None = None) -> dict:
    """shf.model.cross_validate's procedure for any device list. `folds` (test-row indices of each fold) replaces
    GroupKFold's split when given (scripts/hif_fusion_stability.py); every row must be in exactly one fold."""
    X = df[cols].to_numpy(dtype=float)
    y = df["zone"].to_numpy()
    rng = np.random.default_rng(seed)
    oof = np.empty(len(df), dtype=object)
    hits = {d: 0 for d in devices}
    if folds is None:
        splits = list(GroupKFold(n_splits=model.N_FOLDS).split(X, y, df["bus"].to_numpy()))
    else:
        if np.sort(np.concatenate(folds)).tolist() != list(range(len(df))):
            raise ValueError("folds must cover every row exactly once")
        splits = [(np.setdiff1d(np.arange(len(df)), t), t) for t in folds]
    for train, test in splits:
        Xtr = X[train].copy()
        for r in np.flatnonzero(rng.random(len(Xtr)) < model.DROPOUT_RATE):
            Xtr[r, dep[devices[int(rng.integers(len(devices)))]]] = np.nan
        m = model.make_model(seed).fit(Xtr, y[train])
        oof[test] = m.predict(X[test])
        for d in devices:
            Xm = X[test].copy()
            Xm[:, dep[d]] = np.nan
            hits[d] += int((m.predict(Xm) == y[test]).sum())
    return {"pred": oof, "missing_sensor_accuracy": {d: h / len(df) for d, h in hits.items()}}


def tree_rule(df: pd.DataFrame, devices: list[str], children: dict[str, list[str]]) -> np.ndarray:
    """M2 for any feeder (same rule as physics_rule)."""
    names, scores = [], []
    for z in devices:
        around = [z] + children[z]
        for ph in PH:
            scale = np.sqrt(sum(df[f"aux_{d}_S{ph}"].to_numpy() ** 2 for d in around))
            scores.append(df[f"Z{z}_dPres{ph}"].to_numpy() / np.maximum(scale, 1e-9))
            names.append(z)
    return np.asarray(names, dtype=object)[np.argmax(np.vstack(scores), axis=0)]


def tree_report(df: pd.DataFrame, pred: np.ndarray, devices: list[str], missing: dict[str, float] | None = None) -> dict:
    ok = pred == df["zone"].to_numpy()
    slg = (df["ftype"] == "SLG").to_numpy()
    r = df["r"].to_numpy(dtype=float)
    s400 = slg & (r == 400.0)
    inter = df["arc_duty"].to_numpy(dtype=float) < 1.0
    acc = lambda mask: float(ok[mask].mean()) if mask.any() else None  # noqa: E731
    out = {"accuracy": float(ok.mean()),
           "slg_by_resistance": {str(v): acc(slg & (r == v)) for v in sorted(set(r[slg]))},
           "slg400_n": int(s400.sum()),
           "slg400_intermittent": {"n": int((s400 & inter).sum()), "accuracy": acc(s400 & inter)},
           "slg400_continuous": {"n": int((s400 & ~inter).sum()), "accuracy": acc(s400 & ~inter)}}
    if missing is not None:
        worst = min(missing, key=missing.get)
        out["worst_missing_sensor"] = {"device": worst, "accuracy": missing[worst]}
    return out
