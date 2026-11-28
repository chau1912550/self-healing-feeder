"""Branch-level A3 one-line DXF drawings for the 11 other test feeders (AutoCAD).

Drawn directly from results/feeders/feeder_maps.json (bus positions from the OpenDSS bus coordinates,
lines, zones), results/feeders/feeder_details.json (phases, switches, regulators, transformers,
capacitors, loads and underground cables per line or bus) and the normally-open ties of
results/feeders/replay.json, so every line of each published test circuit is on the sheet, coloured by
its switching zone, next to the zone schedule. Buses without coordinates in the OpenDSS model are drawn
at their nearest upstream bus (scripts/export_feeder_maps.py), as on the web pages.

    python scripts/export_feeder_onelines.py --dxf-only    # -> cad/oneline_<feeder>.dxf (11 files)
    python scripts/export_feeder_onelines.py --register    # -> + AutoCAD .dwg & exports/*.pdf/.png, registered

IEEE 123-bus has its own bus-level one-line diagram in shf/cad.py (cad/feeder_oneline.dxf).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import ezdxf
from ezdxf.enums import TextEntityAlignment

from . import cad, config

MAPS_JSON = config.RESULTS / "feeders" / "feeder_maps.json"
DETAILS_JSON = config.RESULTS / "feeders" / "feeder_details.json"
REPLAY_JSON = config.RESULTS / "feeders" / "replay.json"
OUT_DIR = config.ROOT / "cad"

# The 11 official test feeders outside IEEE 123-bus (which has bus-level cad/feeder_oneline.dxf).
OTHER_FEEDERS: tuple[str, ...] = (
    "ieee34",
    "ieee37",
    "ieee13",
    "eu_lv",
    "ieee8500",
    "epri_ckt5",
    "epri_ckt7",
    "epri_ckt24",
    "epri_j1",
    "epri_k1",
    "epri_m1",
)

# Same categorical palette as docs/study/feeders.js for visual consistency across web and CAD.
PALETTE = (
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
    "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#393b79", "#ad494a",
    "#637939", "#8c6d31", "#7b4173", "#3182bd", "#e6550d", "#31a354",
)

TEXT_STYLE = cad.TEXT_STYLE
MAP_W, MAP_H = 250.0, 205.0          # drawing area of the network on the A3 sheet (mm, model space)


def _inputs(maps_path: Path = MAPS_JSON) -> list[Path]:
    """Every file a drawing is made from; details and replay sit next to the map file."""
    return [maps_path, maps_path.with_name(DETAILS_JSON.name), maps_path.with_name(REPLAY_JSON.name)]


def input_sha256(maps_path: Path = MAPS_JSON) -> str:
    """Fingerprint of the files the drawings are made from (stored in each DXF header)."""
    h = hashlib.sha256()
    for f in _inputs(maps_path):
        if f.exists():
            h.update(f.name.encode())
            h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def dxf_path(feeder_id: str, out_dir: Path = OUT_DIR) -> Path:
    return out_dir / f"oneline_{feeder_id}.dxf"


def asset_id(feeder_id: str, kind: str = "pdf") -> str:
    return f"oneline-{feeder_id.replace('_', '-')}-{kind}"


def drawn_from(feeder_id: str, out_dir: Path = OUT_DIR) -> str | None:
    p = dxf_path(feeder_id, out_dir)
    if not p.exists():
        return None
    doc = ezdxf.readfile(p)
    return doc.header.custom_vars.get("SHF_INPUT_SHA256")


def _text(space, s: str, xy, height: float, layer: str, align=TextEntityAlignment.LEFT, **attrs):
    t = space.add_text(s, height=height, dxfattribs={"layer": layer, "style": TEXT_STYLE, **attrs})
    t.set_placement(xy, align=align)
    return t


def _add_blocks(doc) -> None:
    """Symbols drawn around (0, 0) in millimetres, colour BYBLOCK; inserted with a scale that suits the
    density of each network. Shapes follow the IEEE 123-bus sheet (shf/cad.py)."""
    byblock = {"color": 0, "lineweight": -2}
    sq = lambda a: [(-a, -a), (a, -a), (a, a), (-a, a)]  # noqa: E731

    b = doc.blocks.new("SOURCE")
    b.add_circle((0, 0), 5.0, dxfattribs=byblock)
    pts = [(-3.0 + 6.0 * i / 20, 1.8 * math.sin(2 * math.pi * i / 20)) for i in range(21)]
    b.add_lwpolyline(pts, dxfattribs=byblock)

    b = doc.blocks.new("RECLOSER")
    b.add_lwpolyline(sq(3.2), close=True, dxfattribs=byblock)
    _text(b, "R", (0, 0), 3.6, "0", TextEntityAlignment.MIDDLE_CENTER, color=0)

    b = doc.blocks.new("SW_NC")      # measuring device / automated switch at a zone head: filled square
    b.add_lwpolyline(sq(2.6), close=True, dxfattribs=byblock)
    hatch = b.add_hatch(color=0)
    hatch.paths.add_polyline_path(sq(2.6), is_closed=True)

    b = doc.blocks.new("SW_EL")      # switch element in the OpenDSS model: hollow square
    b.add_lwpolyline(sq(2.0), close=True, dxfattribs=byblock)

    b = doc.blocks.new("SW_NO")      # normally-open tie: hollow square with a gap mark
    b.add_lwpolyline(sq(2.6), close=True, dxfattribs=byblock)
    b.add_line((-2.6, -2.6), (2.6, 2.6), dxfattribs=byblock)

    b = doc.blocks.new("REG")        # voltage regulator
    b.add_circle((0, 0), 2.6, dxfattribs=byblock)
    _text(b, "VR", (0, 0), 2.0, "0", TextEntityAlignment.MIDDLE_CENTER, color=0)

    b = doc.blocks.new("XF")         # transformer: two touching circles
    b.add_circle((-1.0, 0), 1.4, dxfattribs=byblock)
    b.add_circle((1.0, 0), 1.4, dxfattribs=byblock)

    b = doc.blocks.new("CAP")        # shunt capacitor to ground, hanging below its bus
    for seg in [((0, 0), (0, -3.0)), ((-2.2, -3.0), (2.2, -3.0)), ((-2.2, -4.2), (2.2, -4.2)), ((0, -4.2), (0, -6.4)),
                ((-1.8, -6.4), (1.8, -6.4)), ((-1.1, -7.2), (1.1, -7.2)), ((-0.4, -8.0), (0.4, -8.0))]:
        b.add_line(*seg, dxfattribs=byblock)

    b = doc.blocks.new("LOAD")       # small arrow into the load
    hatch = b.add_hatch(color=0)
    hatch.paths.add_polyline_path([(0, -1.0), (0.9, 0.6), (-0.9, 0.6)], is_closed=True)


def _fmt_kv(kv: float) -> str:
    if kv < 1:
        return f"{kv:.3f}"
    if float(kv).is_integer():
        return f"{int(kv)}"
    return f"{kv:.2f}".rstrip("0").rstrip(".")


def build_feeder_oneline(feeder_id: str, fdata: dict, det: dict | None = None, ties: dict | None = None) -> ezdxf.document.Drawing:
    """Build a deterministic A3 landscape one-line DXF (units: mm): every line of the feeder at its OpenDSS
    position, coloured by switching zone, with its devices, next to the zone schedule and a legend."""
    det, ties = det or {}, ties or {}
    doc = ezdxf.new("R2018", setup=True, units=4)   # units: millimetres
    doc.styles.add(TEXT_STYLE, font="arial.ttf")
    doc.header["$LWDISPLAY"] = 1
    doc.header["$LTSCALE"] = 1.0
    doc.header["$PSLTSCALE"] = 0

    base_layers = {
        "SOURCE": (7, 35, "feeder source / substation"),
        "DEV-RECLOSER": (1, 35, "feeder-head recloser"),
        "DEV-SWITCH": (7, 30, "measuring devices at the zone heads (study's placement rule)"),
        "DEV-SW-MODEL": (8, 18, "switch elements in the OpenDSS model"),
        "DEV-TIE": (1, 25, "normally-open tie switches in the OpenDSS model"),
        "DEV-REG": (4, 18, "voltage regulators"),
        "DEV-XF": (8, 9, "transformers"),
        "DEV-CAP": (5, 18, "capacitor banks"),
        "LOADS": (8, 9, "load points"),
        "TEXT-BUS": (8, 9, "bus names"),
        "TEXT-MAIN": (7, 18, "primary labels and zone names"),
        "TEXT-SUB": (8, 13, "secondary metadata (kW, buses, line)"),
        "TABLE": (7, 20, "zone schedule table and legend"),
        "TITLE": (7, 25, "A3 sheet border and title block (paper space)"),
    }
    for name, (aci, lw, desc) in base_layers.items():
        lay = doc.layers.add(name, color=aci, lineweight=lw)
        lay.description = desc

    zones: list[dict] = list(fdata["zones"])
    for i, z in enumerate(zones):
        lay = doc.layers.add(f"ZONE-{z['name']}", color=7, lineweight=-3)
        lay.rgb = cad._rgb(PALETTE[i % len(PALETTE)])
        lay.description = f"lines of switching zone {z['name']}"

    _add_blocks(doc)
    msp = doc.modelspace()
    buses, edges = fdata["buses"], fdata["edges"]
    kinds, phases, ug = det.get("edge_kind", ""), det.get("edge_phases", []), set(det.get("ug_edges", []))

    # the network: OpenDSS coordinates (already rescaled to 0..1000 by export_feeder_maps.py) fitted into the map area
    xs, ys = [b[1] for b in buses], [b[2] for b in buses]
    bx0, bx1, by0, by1 = min(xs), max(xs), min(ys), max(ys)
    k = min(MAP_W / ((bx1 - bx0) or 1), MAP_H / ((by1 - by0) or 1))
    ox, oy = (MAP_W - (bx1 - bx0) * k) / 2, (MAP_H - (by1 - by0) * k) / 2

    def P(i: int) -> tuple[float, float]:
        return (round(ox + (buses[i][1] - bx0) * k, 3), round(oy + (buses[i][2] - by0) * k, 3))

    lens = sorted(math.dist(P(a), P(b)) for a, b, _z in edges if a != b)
    med = lens[len(lens) // 2] if lens else 5.0
    dense = len(edges) > 1500
    sym = max(0.16, min(0.6, med / 7.0))                   # scale of the small symbols, from the typical span length
    lw = {3: 25, 2: 18, 1: 9} if dense else {3: 50, 2: 35, 1: 18}

    def zname(zi):
        return zones[zi]["name"] if zi is not None and 0 <= zi < len(zones) else None

    for e, (a, b, zi) in enumerate(edges):
        if a == b:
            continue
        zn = zname(zi)
        ph = phases[e] if e < len(phases) else 3
        attrs = {"layer": f"ZONE-{zn}" if zn else "SOURCE", "lineweight": lw.get(ph, 18)}
        if e in ug:
            attrs["linetype"] = "DASHED"
            attrs["ltscale"] = 2.0
        msp.add_line(P(a), P(b), dxfattribs=attrs)

    n_dev = {"S": 0, "R": 0, "T": 0}
    sym_of = {"S": ("SW_EL", "DEV-SW-MODEL"), "R": ("REG", "DEV-REG"), "T": ("XF", "DEV-XF")}
    for e, (a, b, _zi) in enumerate(edges):
        kd = kinds[e] if e < len(kinds) else "L"
        if kd not in n_dev:
            continue
        n_dev[kd] += 1
        (x1, y1), (x2, y2) = P(a), P(b)
        blk, lay = sym_of[kd]
        msp.add_blockref(blk, ((x1 + x2) / 2, (y1 + y2) / 2), dxfattribs={"layer": lay, "xscale": sym, "yscale": sym})
    for bi, _kw in det.get("loads", []):
        if 0 <= bi < len(buses):
            msp.add_blockref("LOAD", P(bi), dxfattribs={"layer": "LOADS", "xscale": sym, "yscale": sym})
    caps = [c for c in det.get("caps", []) if 0 <= c[0] < len(buses)]
    for bi, kvar in caps:
        cs = max(sym, 0.35)
        msp.add_blockref("CAP", P(bi), dxfattribs={"layer": "DEV-CAP", "xscale": cs, "yscale": cs})
        if not dense:
            x, y = P(bi)
            _text(msp, f"{kvar:,.0f} kvar", (x + 1.4, y - 2.6), 1.5, "DEV-CAP", TextEntityAlignment.MIDDLE_LEFT)
    name_at = {b[0]: i for i, b in enumerate(buses)}
    tie_n = 0
    for tname, t in sorted(ties.items()):
        if t.get("bus1") in name_at and t.get("bus2") in name_at:
            pa, pb = P(name_at[t["bus1"]]), P(name_at[t["bus2"]])
            msp.add_line(pa, pb, dxfattribs={"layer": "DEV-TIE", "linetype": "DASHED", "ltscale": 2.0})
            mid = ((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2)
            msp.add_blockref("SW_NO", mid, dxfattribs={"layer": "DEV-TIE", "xscale": 0.7, "yscale": 0.7})
            _text(msp, f"{t.get('line', tname)} N.O.", (mid[0] + 2.4, mid[1] + 1.6), 1.8, "DEV-TIE", TextEntityAlignment.BOTTOM_LEFT)
            tie_n += 1
    if len(buses) <= 60:
        for i, b in enumerate(buses):
            x, y = P(i)
            _text(msp, str(b[0]), (x + 0.9, y + 0.9), 1.5, "TEXT-BUS", TextEntityAlignment.BOTTOM_LEFT)

    # zone heads: the measuring device the study placed at each zone's first bus, and the zone's name and load
    head_name = next((z["name"] for z in zones if not z.get("parent")), zones[0]["name"] if zones else None)
    for i, z in enumerate(zones):
        if z.get("start") is None or not (0 <= z["start"] < len(buses)):
            continue
        hx, hy = P(z["start"])
        lay = f"ZONE-{z['name']}"
        if z["name"] == head_name:
            msp.add_blockref("RECLOSER", (hx, hy), dxfattribs={"layer": "DEV-RECLOSER", "xscale": 0.55, "yscale": 0.55})
        else:
            msp.add_blockref("SW_NC", (hx, hy), dxfattribs={"layer": lay, "xscale": 0.55, "yscale": 0.55})
        members = [P(j) for j, b in enumerate(buses) if b[3] == i]
        if members:
            cx = sum(p[0] for p in members) / len(members)
            cy = sum(p[1] for p in members) / len(members)
            lx, ly = min(members, key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)
        else:
            lx, ly = hx, hy
        _text(msp, z["name"], (lx + 1.6, ly + 2.8), 3.2, lay, TextEntityAlignment.BOTTOM_LEFT)
        _text(msp, f"{float(z['kw']):,.0f} kW", (lx + 1.6, ly + 1.2), 2.0, lay, TextEntityAlignment.TOP_LEFT)

    # source at the head bus
    head_bus = fdata.get("head_bus", 0)
    if not (0 <= head_bus < len(buses)):
        head_bus = 0
    sx, sy = P(head_bus)
    msp.add_blockref("SOURCE", (sx - 7.0, sy), dxfattribs={"layer": "SOURCE", "xscale": 0.8, "yscale": 0.8})
    msp.add_line((sx - 3.0, sy), (sx, sy), dxfattribs={"layer": "SOURCE", "lineweight": 35})

    label = str(fdata["label"])
    root_bus = str(fdata["root"])
    kv_s = _fmt_kv(float(fdata["root_kv_ll"]))
    hz_s = f"{int(round(float(fdata['hz'])))}"
    total_kw = sum(float(z["kw"]) for z in zones)
    total_buses = int(fdata.get("buses_drawn", len(buses)))
    _text(msp, f"{label.upper()} ONE-LINE DIAGRAM", (0.0, MAP_H + 15.0), 4.6, "TEXT-MAIN")
    sub = (f"Source bus {root_bus} · {kv_s} kV L-L · {hz_s} Hz · {len(zones)} zones · {total_kw:,.0f} kW · "
           f"{total_buses:,} buses · {len(edges):,} lines at their OpenDSS bus coordinates (official model, simulation only)")
    _text(msp, sub, (0.0, MAP_H + 8.5), 2.4, "TEXT-SUB")
    if float(fdata.get("coord_share", 1)) < 1:
        _text(msp, f"{100 * float(fdata['coord_share']):.1f}% of the buses have coordinates in the model; "
                   "the others are drawn at their nearest upstream bus.", (0.0, MAP_H + 4.0), 2.2, "TEXT-SUB")

    # zone schedule table to the right of the map
    tx = MAP_W + 12.0
    col_w = [18.0, 18.0, 34.0, 22.0, 16.0, 16.0]
    headers = ["ZONE", "UPSTREAM", "SWITCH LINE", "LOAD (kW)", "BUSES", "kV"]
    tw = sum(col_w)
    tr_h = 7.0 if len(zones) <= 13 else 5.6
    t_top = MAP_H + 6.0
    _text(msp, "ZONE SCHEDULE (5%-LOAD PLACEMENT RULE)", (tx, t_top + 4.0), 3.0, "TABLE")
    msp.add_lwpolyline([(tx, t_top), (tx + tw, t_top), (tx + tw, t_top - tr_h), (tx, t_top - tr_h)],
                       close=True, dxfattribs={"layer": "TABLE", "lineweight": 30})
    cx_col = tx
    for h_txt, w in zip(headers, col_w):
        _text(msp, h_txt, (cx_col + 2.0, t_top - tr_h / 2), 2.2, "TABLE", TextEntityAlignment.MIDDLE_LEFT)
        cx_col += w
    for idx, z in enumerate(zones):
        ry0 = t_top - (idx + 1) * tr_h
        ry1 = ry0 - tr_h
        msp.add_line((tx, ry1), (tx + tw, ry1), dxfattribs={"layer": "TABLE", "lineweight": 13})
        vals = [z["name"], z.get("parent") or "Source", str(z.get("line", "-"))[:18], f"{float(z['kw']):,.0f}",
                f"{int(z['buses']):,}", _fmt_kv(float(z.get("kv_ll", fdata["root_kv_ll"])))]
        cx_col = tx
        for j, (val, w) in enumerate(zip(vals, col_w)):
            align = TextEntityAlignment.MIDDLE_RIGHT if j >= 3 else TextEntityAlignment.MIDDLE_LEFT
            px_t = cx_col + w - 2.0 if j >= 3 else cx_col + 2.0
            _text(msp, val, (px_t, (ry0 + ry1) / 2), 2.2, f"ZONE-{z['name']}" if j == 0 else "TEXT-MAIN", align)
            cx_col += w
    t_bot = t_top - (len(zones) + 1) * tr_h
    tot_bot = t_bot - tr_h
    msp.add_lwpolyline([(tx, t_top), (tx + tw, t_top), (tx + tw, tot_bot), (tx, tot_bot)],
                       close=True, dxfattribs={"layer": "TABLE", "lineweight": 25})
    cx_col = tx
    for w in col_w[:-1]:
        cx_col += w
        msp.add_line((cx_col, t_top), (cx_col, tot_bot), dxfattribs={"layer": "TABLE", "lineweight": 13})
    _text(msp, "TOTAL", (tx + 2.0, (t_bot + tot_bot) / 2), 2.3, "TABLE", TextEntityAlignment.MIDDLE_LEFT)
    _text(msp, f"{len(zones)} zones", (tx + col_w[0] + 2.0, (t_bot + tot_bot) / 2), 2.2, "TEXT-SUB", TextEntityAlignment.MIDDLE_LEFT)
    _text(msp, f"{total_kw:,.0f}", (tx + sum(col_w[:4]) - 2.0, (t_bot + tot_bot) / 2), 2.3, "TABLE", TextEntityAlignment.MIDDLE_RIGHT)
    _text(msp, f"{total_buses:,}", (tx + sum(col_w[:5]) - 2.0, (t_bot + tot_bot) / 2), 2.3, "TABLE", TextEntityAlignment.MIDDLE_RIGHT)

    # legend under the table: only what this sheet shows, each with its count
    n_ug = len([e for e in ug if 0 <= e < len(edges)])
    rows = [("SOURCE", "SOURCE", 0.6, f"Substation / feeder source (bus {root_bus})"),
            ("RECLOSER", "DEV-RECLOSER", 0.55, f"Feeder-head recloser (zone {head_name})"),
            ("SW_NC", "DEV-SWITCH", 0.55, "Measuring device at each zone head (study's 5%-load rule)"),
            ("line3", None, None, "3-phase line (heavy), 2-phase, 1-phase (light); colour = zone")]
    if n_ug:
        rows.append(("ug", None, None, f"Underground cable, line code ug_ ({n_ug:,} sections)"))
    if n_dev["S"]:
        rows.append(("SW_EL", "DEV-SW-MODEL", 0.6, f"Switch element in the OpenDSS model ({n_dev['S']:,})"))
    if tie_n:
        rows.append(("SW_NO", "DEV-TIE", 0.6, f"Normally-open tie in the OpenDSS model ({tie_n})"))
    if n_dev["R"]:
        rows.append(("REG", "DEV-REG", 0.6, f"Voltage regulator ({n_dev['R']:,})"))
    if n_dev["T"]:
        rows.append(("XF", "DEV-XF", 0.8, f"Transformer ({n_dev['T']:,})"))
    if caps:
        rows.append(("CAP", "DEV-CAP", 0.5, f"Capacitor bank ({len(caps):,})"))
    if det.get("loads"):
        rows.append(("LOAD", "LOADS", 1.4, f"Load point ({len(det['loads']):,})"))
    step = 6.0 if len(zones) <= 13 else 5.2
    ly = tot_bot - 7.0
    _text(msp, "LEGEND", (tx, ly), 2.8, "TABLE")
    for r, (blk, lay, sc, txt) in enumerate(rows):
        y = ly - 5.5 - r * step
        if blk == "line3":
            for j, w in enumerate((50, 35, 18)):
                yy = y + 1.2 - j * 1.2
                msp.add_line((tx + 1.0, yy), (tx + 10.0, yy), dxfattribs={"layer": "TEXT-MAIN", "lineweight": w})
        elif blk == "ug":
            msp.add_line((tx + 1.0, y), (tx + 10.0, y), dxfattribs={"layer": "TEXT-MAIN", "linetype": "DASHED", "ltscale": 2.0, "lineweight": 25})
        else:
            msp.add_blockref(blk, (tx + 5.5, y), dxfattribs={"layer": lay, "xscale": sc, "yscale": sc})
        _text(msp, txt, (tx + 14.0, y), 2.2, "TEXT-SUB", TextEntityAlignment.MIDDLE_LEFT)
    leg_bot = ly - 5.5 - len(rows) * step

    x_min, x_max = -14.0, tx + tw + 6.0
    y_min, y_max = min(-4.0, leg_bot - 2.0), MAP_H + 22.0
    doc.header["$EXTMIN"] = (x_min, y_min, 0)
    doc.header["$EXTMAX"] = (x_max, y_max, 0)
    doc.set_modelspace_vport(height=(y_max - y_min) * 1.05, center=((x_min + x_max) / 2, (y_min + y_max) / 2))
    _sheet(doc, (x_min, y_min, x_max, y_max), feeder_id, fdata, total_kw, total_buses)
    if "Layout1" in doc.layouts.names():
        doc.layouts.delete("Layout1")
    return doc


def _sheet(doc, ext: tuple[float, float, float, float], feeder_id: str, fdata: dict,
           total_kw: float, total_buses: int) -> None:
    """A3 landscape paper-space layout matching shf/cad.py ('A3 ONE-LINE', 420 x 297 mm)."""
    x0, y0, x1, y1 = ext
    lay = doc.layouts.new("A3 ONE-LINE")
    lay.page_setup(size=(420, 297), margins=(0, 0, 0, 0), units="mm")
    W, H, m, tb = 420.0, 297.0, 10.0, 34.0
    lay.add_lwpolyline([(m, m), (W - m, m), (W - m, H - m), (m, H - m)], close=True,
                       dxfattribs={"layer": "TITLE", "lineweight": 50})
    vw, vh = W - 2 * m - 4.0, H - 2 * m - tb - 6.0
    vc = (W / 2, m + tb + 3.0 + vh / 2)
    view_h = max(y1 - y0, (x1 - x0) * vh / vw) * 1.04
    lay.add_viewport(center=vc, size=(vw, vh), view_center_point=((x0 + x1) / 2, (y0 + y1) / 2), view_height=view_h)
    lay.add_line((m, m + tb), (W - m, m + tb), dxfattribs={"layer": "TITLE", "lineweight": 35})
    cols = [m, 155.0, 255.0, 335.0, W - m]
    for x in cols[1:-1]:
        lay.add_line((x, m), (x, m + tb), dxfattribs={"layer": "TITLE", "lineweight": 25})
    kv_s = _fmt_kv(float(fdata["root_kv_ll"]))
    hz_s = f"{int(round(float(fdata['hz'])))}"
    cells = [
        (f"{str(fdata['label']).upper()} ({kv_s} kV · {hz_s} Hz)",
         [f"One-line diagram, every line ({len(fdata['zones'])} FLISR zones)",
          f"{total_kw:,.0f} kW total load · {total_buses:,} buses drawn"]),
        ("PROJECT", ["Self-Healing Feeder (FLISR study)", "Simulation only, not a field drawing"]),
        ("DRAWN FROM", ["results/feeders/feeder_maps.json", f"+ feeder_details.json · OpenDSS {feeder_id}"]),
        ("SHEET", ["Scale: NTS (OpenDSS bus coordinates)", "Author: C. Nguyen · Sheet 1 of 1"]),
    ]
    for (title, lines), xa, _xb in zip(cells, cols, cols[1:]):
        _text(lay, title, (xa + 3.0, m + tb - 7.0), 4.0 if xa == m else 3.0, "TITLE")
        for i, s in enumerate(lines):
            _text(lay, s, (xa + 3.0, m + tb - 16.0 - i * 7.0), 3.1 if xa == m else 2.5, "TITLE")


def export_one(feeder_id: str, out_path: Path | None = None, maps_path: Path = MAPS_JSON) -> Path:
    data = json.loads(maps_path.read_text(encoding="utf-8"))
    if feeder_id not in data["feeders"]:
        raise KeyError(f"feeder {feeder_id!r} not in {maps_path}")
    _maps, det_path, rep_path = _inputs(maps_path)
    det = json.loads(det_path.read_text(encoding="utf-8"))["feeders"].get(feeder_id, {}) if det_path.exists() else {}
    rep = json.loads(rep_path.read_text(encoding="utf-8"))["feeders"].get(feeder_id, {}) if rep_path.exists() else {}
    doc = build_feeder_oneline(feeder_id, data["feeders"][feeder_id], det, rep.get("ties", {}))
    doc.header.custom_vars.append("SHF_INPUT_SHA256", input_sha256(maps_path))
    doc.header.custom_vars.append("SHF_SOURCE", "scripts/export_feeder_onelines.py from results/feeders/feeder_maps.json, feeder_details.json, replay.json")
    path = out_path or dxf_path(feeder_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    fixed = ezdxf.options.write_fixed_meta_data_for_testing
    ezdxf.options.write_fixed_meta_data_for_testing = True
    try:
        doc.saveas(path)
    finally:
        ezdxf.options.write_fixed_meta_data_for_testing = fixed
    path.write_text(cad._stable(path.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    return path


def export_all(out_dir: Path = OUT_DIR, maps_path: Path = MAPS_JSON) -> dict[str, Path]:
    return {fid: export_one(fid, dxf_path(fid, out_dir), maps_path) for fid in OTHER_FEEDERS}
