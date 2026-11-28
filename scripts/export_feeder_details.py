"""Equipment detail for the 3D feeder view: phases and kind of every drawn line, loads, capacitors, regulators.

Reads results/feeders/feeder_maps.json (bus positions and edges, from scripts/export_feeder_maps.py), compiles
the same official OpenDSS circuits the same way, and for every drawn edge looks up the element that joins its
two buses: its number of phases and its kind (L line, S switch, T transformer, R voltage regulator, X reactor),
and whether the line is an underground cable. None of the 12 models sets OpenDSS LineType (all default to overhead)
or uses CNData/TSData, so "underground" is read from the line code name: every cable code in these models starts
with "ug_" or "ug-" (Ckt5, Ckt24, J1, K1). It also sums the load kW and capacitor kvar on each drawn bus. The arrays follow the edge order of
feeder_maps.json exactly, and the file stores that file's SHA-256 so a viewer can tell when the two drift apart.

    python scripts/export_feeder_details.py      # ~10 s -> results/feeders/feeder_details.json (+ run record)

Simulation only: this is drawing data taken from the published test-feeder models, not field data.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path

import opendssdirect as dss

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from shf import config, feeder, provenance, transfer  # noqa: E402
import export_feeder_maps as efm  # noqa: E402
import multi_feeder_eval as mfe  # noqa: E402

MAPS = config.RESULTS / "feeders" / "feeder_maps.json"
OUT = config.RESULTS / "feeders" / "feeder_details.json"
UG = re.compile(r"ug[_-]")       # line code of an underground cable (see the module docstring)


def _b(s: str) -> str:
    return s.split(".")[0].lower()


def _compile(name: str) -> bool:
    """Compile and solve a feeder exactly as scripts/export_feeder_maps.py does."""
    if name == "ieee123":
        transfer.load_feeder("ieee123")
        feeder.set_normal_configuration()
        feeder.solve(controls=True)
        return True
    if name in ("ieee34", "ieee37"):
        transfer.load_feeder(name)
        return True
    conv, _, _, _ = mfe._compile_feeder(mfe.FEEDER_SPECS[name])
    return bool(conv)


def _elements() -> dict[frozenset, tuple[str, int, bool]]:
    """{bus pair: (kind, phases, underground)} for every enabled two-terminal Line, Transformer and Reactor."""
    regs = set()
    for n in dss.RegControls.AllNames():
        dss.RegControls.Name(n)
        regs.add(dss.RegControls.Transformer().lower())
    out: dict[frozenset, tuple[str, int, bool]] = {}
    for kind, names in (("Line", dss.Lines.AllNames()), ("Transformer", dss.Transformers.AllNames()),
                        ("Reactor", dss.Reactors.AllNames())):
        for n in names:
            dss.Circuit.SetActiveElement(f"{kind}.{n}")
            if not dss.CktElement.Enabled():
                continue
            bs = dss.CktElement.BusNames()
            if len(bs) < 2:
                continue
            u, v = _b(bs[0]), _b(bs[1])
            if u == v:
                continue
            ph = int(dss.CktElement.NumPhases())
            ug = False
            if kind == "Line":
                dss.Lines.Name(n)
                ug = bool(UG.match(dss.Lines.LineCode().lower()))
                try:
                    ch = "S" if dss.Lines.IsSwitch() else "L"
                except Exception:  # older engine without the Switch flag
                    ch = "L"
            elif kind == "Transformer":
                ch = "R" if n.lower() in regs else "T"
            else:
                ch = "X"
            key = frozenset((u, v))
            # a transformer or regulator wins over a parallel jumper line, as in the bus graphs
            if key not in out or ch in ("T", "R"):
                out[key] = (ch, ph, ug)
    return out


def _per_bus(getter_names, cls: str, value) -> dict[str, float]:
    tot: dict[str, float] = {}
    for n in getter_names():
        dss.Circuit.SetActiveElement(f"{cls}.{n}")
        if not dss.CktElement.Enabled():
            continue
        b = _b(dss.CktElement.BusNames()[0])
        tot[b] = tot.get(b, 0.0) + float(value(n))
    return tot


def _load_kw(n: str) -> float:
    dss.Loads.Name(n)
    return dss.Loads.kW()


def _cap_kvar(n: str) -> float:
    dss.Capacitors.Name(n)
    return dss.Capacitors.kvar()


def main() -> None:
    t0 = time.time()
    maps_bytes = MAPS.read_bytes()
    maps = json.loads(maps_bytes)
    out = {"simulation_only": True,
           "what": "Per-edge phases and kind (L line, S switch, T transformer, R regulator, X reactor) in the edge "
                   "order of feeder_maps.json, the underground edges, plus load kW and capacitor kvar per drawn bus",
           "ug_rule": "an edge is underground when its OpenDSS line code starts with 'ug_' or 'ug-' (no model sets LineType)",
           "maps_sha256": hashlib.sha256(maps_bytes.replace(b"\r\n", b"\n")).hexdigest(),
           "feeders": {}}
    for name in efm.ORDER:
        f = maps["feeders"].get(name)
        if f is None:
            continue
        ts = time.time()
        if not _compile(name):
            print(f"{name}: base case did not converge, skipped")
            continue
        el = _elements()
        names = [b[0] for b in f["buses"]]
        idx = {b: i for i, b in enumerate(names)}
        kinds, phases, ug_edges, miss = [], [], [], 0
        for a, b, *_ in f["edges"]:
            k = el.get(frozenset((names[a], names[b])))
            if k is None:
                miss += 1
                kinds.append("?")
                phases.append(0)
            else:
                kinds.append(k[0])
                phases.append(k[1])
                if k[2]:
                    ug_edges.append(len(kinds) - 1)
        loads = _per_bus(dss.Loads.AllNames, "Load", _load_kw)
        caps = _per_bus(dss.Capacitors.AllNames, "Capacitor", _cap_kvar)
        out["feeders"][name] = {
            "edge_kind": "".join(kinds),
            "edge_phases": phases,
            "edges_unmatched": miss,
            "ug_edges": ug_edges,
            "loads": [[idx[b], round(kw, 1)] for b, kw in sorted(loads.items()) if b in idx and kw > 0],
            "caps": [[idx[b], round(kv, 1)] for b, kv in sorted(caps.items()) if b in idx and kv > 0],
        }
        d = out["feeders"][name]
        print(f"{name:10s} edges {len(kinds):5d} (unmatched {miss:3d})  "
              f"S {kinds.count('S'):3d}  T {kinds.count('T'):4d}  R {kinds.count('R'):2d}  ug {len(ug_edges):3d}  "
              f"loads {len(d['loads']):4d}  caps {len(d['caps']):2d}  [{time.time() - ts:.1f}s]")
    out["runtime_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8")
    provenance.record("feeder_details", [OUT])
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KiB) in {out['runtime_s']} s")


if __name__ == "__main__":
    main()
