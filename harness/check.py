"""Project health check: is every stated number still true, is every page fresh, is nothing secret in git?

    python harness/check.py           # all checks (about 1 s)
    python harness/check.py --tests   # also run the pytest suite

Run it after every change and before every commit. It exits with code 1 if anything fails,
and each failure says which file to fix and how. What it checks:

  facts      every number in harness/facts.toml appears, as computed from results/, in its files
  forbidden  no claim or stale wording listed in harness/facts.toml
  fresh      published copies (docs/data, docs/monitor, error analysis, hourly study) match the latest run
  links      every relative link in the Markdown files points to a file that exists
  secrets    no API key or .env file is tracked by git
  apis       config/apis.md, .env.example and the code agree on which APIs exist
  workflow   every app export in workflow.toml (AutoCAD, SolidWorks, LTspice, Factory IO) is fresh
  readguide  every <figure> on the static pages has a "How to read" box (AGENTS.md rule 9)
  scripts    every inline <script> of the built pages parses (node --check), so a text edit cannot break a page
  numbers    NUMBERS.md (every key number with its source) matches the results (scripts/key_numbers.py)
  appendonly harness/kaggle_runs.json and harness/numbers_history.json keep every entry they had at git HEAD
             (Kaggle pulls and number changes are only ever added, never replaced; owner, 2026-11-30)
  counts     run records, result files and (with --tests) Tier-2 tests, wherever the guides state them
  plannums   every number in research/*/PLAN.md equals a value in a result file it cites, or is listed with
             its reason in harness/plan_numbers.toml
  facts `after`  every copy of a number written after a listed phrase is the current one
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RES = ROOT / "results"
PROSE = ["README.md", *sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "docs").rglob("*.md"))]
results: list[tuple[str, str, str]] = []   # (status, check, detail)


def report(ok: bool, check: str, detail: str, warn: bool = False) -> None:
    results.append(("PASS" if ok else ("WARN" if warn else "FAIL"), check, detail))


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def num(v: str):
    try:
        f = float(v)
        return int(f) if f.is_integer() and "." not in v else f
    except ValueError:
        return v


def namespace() -> dict:
    from shf.dashboard_text import FAQ
    m = json.loads(read("results/metrics.json"))
    e = json.loads(read("results/error_analysis/error_analysis.json"))
    with open(RES / "restoration.csv", encoding="utf-8") as f:
        r = [{k: num(v) for k, v in row.items()} for row in csv.DictReader(f)]
    mon = json.loads(read("docs/monitor/data.json"))
    hp = RES / "hourly" / "hourly.json"
    h = json.loads(hp.read_text(encoding="utf-8")) if hp.exists() else None
    spp = RES / "spice" / "summary.json"
    sp = json.loads(spp.read_text(encoding="utf-8")) if spp.exists() else None
    def _opt(rel: str):
        p = RES / rel
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def replay_cells(f: dict) -> str:
        """The two restoration cells of one feeder's row in research/multi-feeder-replay/PLAN.md section 7: does the
        normal state pass the restoration check (and why not), and how many plans end outside Range A."""
        b, lim = f["base_case"], f["limits"]
        why = ([f"Vmin {b['vmin_pu']:.3f}"] if b["vmin_pu"] < lim["v_min_pu"] else [])             + ([f"Vmax {b['vmax_pu']:.3f}"] if b["vmax_pu"] > lim["v_max_pu"] else [])             + ([f"{b['overloaded_lines']} lines over emergency"] if b["overloaded_lines"] else [])
        out = sum(p["final_vmin_pu"] < lim["v_min_pu"] or p["final_vmax_pu"] > lim["v_max_pu"] for p in f["plans"].values())
        return f"| {'yes' if b['ok'] else 'no (' + ', '.join(why) + ')'} | {out}/{len(f['plans'])} |"

    return {
        "m": m, "e": e, "r": r, "mon": mon, "h": h, "sp": sp, "faq": len(FAQ),
        "rp": _opt("feeders/replay.json"), "replay_cells": replay_cells, "s4f": _opt("slg400/feeders.json"),
        "hff": _opt("hif_fusion_feeders/summary.json"),
        "hffs": _opt("hif_fusion_feeders/stability.json"),
        "s4": _opt("slg400/summary.json"),
        "t1real": json.loads(read("hif_sensor/results/real_vehif.json")),
        "hff_bar": __import__("shf.config", fromlist=["HFF_HELP_GAIN"]).HFF_HELP_GAIN,
        "tr2": _opt("transfer/phase2_ieee123.json"),
        "tr2b": _opt("transfer/phase2b_bus_location.json"),
        "tr3": _opt("transfer/phase3_ieee34.json"),
        "tr37": _opt("transfer/phase3_ieee37.json"),
        "tr2b37": _opt("transfer/phase2b_bus_ieee37.json"),
        "agds": _opt("active_grid/dataset_summary.json"),
        "ag123": _opt("active_grid/phase_active_ieee123.json"),
        "ag34": _opt("active_grid/phase_active_ieee34.json"),
        "agconf": _opt("active_grid/conformal_safety.json"),
        "agpost": _opt("active_grid/conformal_posthoc.json"),
        "ag37": _opt("active_grid_ieee37/phase_active_ieee37.json"),
        "ag37post": _opt("active_grid_ieee37/conformal_posthoc.json"),
        "ag37cal": _opt("active_grid_ieee37/conformal_calsize.json"),
        "mfb": _opt("transfer/multi_feeder_benchmark.json"),
        "s2l": _opt("transfer/signal_to_load.json"),
        "hif_ds": _opt("hif_fusion/dataset_summary.json"),
        "hif_p123": _opt("hif_fusion/passive_ieee123.json"),
        "hif_p34": _opt("hif_fusion/passive_ieee34.json"),
        "hif_a123": _opt("hif_fusion/active_ieee123.json"),
        "hif_a34": _opt("hif_fusion/active_ieee34.json"),
        "hif_conf": _opt("hif_fusion/conformal_hif.json"),
        "hif_real_ds": _opt("hif_fusion_realistic/dataset_summary.json"),
        "hif_real_p123": _opt("hif_fusion_realistic/passive_ieee123.json"),
        "hif_real_p34": _opt("hif_fusion_realistic/passive_ieee34.json"),
        "hif_real_a123": _opt("hif_fusion_realistic/active_ieee123.json"),
        "hif_real_a34": _opt("hif_fusion_realistic/active_ieee34.json"),
        "hif_real_conf": _opt("hif_fusion_realistic/conformal_hif.json"),
        "hif_real_sum": _opt("hif_fusion_realistic/summary.json"),
        "ct": _opt("comtrade/summary.json"),
        "pz": {row["zone"]: {k: num(v) for k, v in row.items()} for row in csv.DictReader(
            open(RES / "error_analysis" / "per_zone_ml.csv", encoding="utf-8"))},
        "defer": {t["threshold"]: t for t in e["defer_low_confidence"]},
        "pct": lambda x, d=1: f"{100 * x:.{d}f}%",
        "comma": lambda n: f"{round(n):,}",
        "f1": lambda x: f"{x:.1f}",
        "round": round, "min": min, "max": max, "sum": sum, "len": len, "str": str, "list": list,
    }


def check_facts(spec: dict, ns: dict) -> None:
    for fact in spec.get("fact", []):
        try:
            val = eval(fact["expr"], {"__builtins__": {}, **ns})   # expressions come from our own facts.toml
        except Exception as ex:  # noqa: BLE001
            report(False, "facts", f"{fact['id']}: expression failed ({ex})")
            continue
        if val is None:
            report(False, "facts", f"{fact['id']}: not in results yet; re-run python run.py", warn=True)
            continue
        texts = val if isinstance(val, list) else [val]
        for rel in fact["in"]:
            body = read(rel)
            missing = [t for t in texts if t not in body]
            # `after`: every place one of these phrases is written must be followed by the fact's text, so a second
            # copy of a number cannot stay stale while the first one is updated
            stale = [body[i:i + len(a) + 24].replace("\n", " ") for a in fact.get("after", [])
                     for i in (m.start() for m in re.finditer(re.escape(a), body))
                     if not any(body.startswith(t, i + len(a)) or body.startswith(t, i) for t in texts)]
            report(not missing and not stale, "facts",
                   f"{fact['id']} in {rel}" + (f": expected {missing} ({fact['what']}); update the text to the latest run"
                                               if missing else f": stale copy {stale}, expected {texts}" if stale
                                               else f" = {', '.join(texts)}"))


def check_forbidden(spec: dict) -> None:
    for rule in spec.get("forbidden", []):
        hits = [f"{rel}:{i}" for rel in rule.get("files", PROSE)
                for i, line in enumerate(read(rel).splitlines(), 1) if rule["text"].lower() in line.lower()]
        report(not hits, "forbidden", f"'{rule['text']}'" + (f" found at {', '.join(hits)}. {rule['why']}" if hits else ""))


def _same_text(a: Path, b: Path) -> bool:
    """Same content, ignoring CRLF vs LF (git rewrites line endings on checkout with autocrlf)."""
    return a.read_bytes().replace(b"\r\n", b"\n") == b.read_bytes().replace(b"\r\n", b"\n")


def check_fresh(ns: dict) -> None:
    m, e = ns["m"], ns["e"]
    acc = m["fault_location"]["ml_full"]["accuracy"]
    same = e["faults"] == m["dataset"]["rows"] and abs(e["ml_accuracy"] - acc) < 1e-3
    report(same, "fresh", "error analysis matches the latest run" if same else
           "results/error_analysis is from an older run: python scripts/error_analysis.py")
    mon_ok = abs(ns["mon"]["metrics"]["ml_acc"] - acc) < 1e-9
    report(mon_ok, "fresh", "docs/monitor/data.json matches the latest run" if mon_ok else
           "docs/monitor/data.json is stale: python scripts/export_control_room.py")
    h = ns["h"]
    if h is None or not h.get("load_shape"):
        report(False, "fresh", "results/hourly has no per-hour results: python scripts/load_shape.py, then "
               "python scripts/hourly_restoration.py (or notebooks/kaggle_hourly.ipynb)", warn=True)
    else:
        lv = h["by_level"]
        peak = lv["kW_restored_by_tie"][lv["level"].index(1.0)]
        same = abs(peak - m["restoration"]["kW_restored_by_tie_total"]) < 1e-6
        report(same, "fresh", "hourly study matches restoration.csv at peak load" if same else
               "results/hourly is from an older run: python scripts/hourly_restoration.py")
    stale = []
    extra_pub = {
        "dataset_ieee37.json": RES / "transfer" / "dataset_ieee37.json",
        "phase3_ieee37.json": RES / "transfer" / "phase3_ieee37.json",
        "phase2b_bus_ieee37.json": RES / "transfer" / "phase2b_bus_ieee37.json",
        "active_ieee37_dataset_summary.json": RES / "active_grid_ieee37" / "dataset_summary.json",
        "phase_active_ieee37.json": RES / "active_grid_ieee37" / "phase_active_ieee37.json",
        "active_ieee37_conformal_safety.json": RES / "active_grid_ieee37" / "conformal_safety.json",
        "active_ieee37_conformal_posthoc.json": RES / "active_grid_ieee37" / "conformal_posthoc.json",
        "active_ieee37_conformal_calsize.json": RES / "active_grid_ieee37" / "conformal_calsize.json",
        "multi_feeder_benchmark.json": RES / "transfer" / "multi_feeder_benchmark.json",
        "multi_feeder_benchmark.csv": RES / "transfer" / "multi_feeder_benchmark.csv",
        "hif_fusion_dataset_summary.json": RES / "hif_fusion" / "dataset_summary.json",
        "hif_fusion_passive_ieee123.json": RES / "hif_fusion" / "passive_ieee123.json",
        "hif_fusion_passive_ieee34.json": RES / "hif_fusion" / "passive_ieee34.json",
        "hif_fusion_active_ieee123.json": RES / "hif_fusion" / "active_ieee123.json",
        "hif_fusion_active_ieee34.json": RES / "hif_fusion" / "active_ieee34.json",
        "hif_fusion_conformal_hif.json": RES / "hif_fusion" / "conformal_hif.json",
        "hif_fusion_realistic_dataset_summary.json": RES / "hif_fusion_realistic" / "dataset_summary.json",
        "hif_fusion_realistic_passive_ieee123.json": RES / "hif_fusion_realistic" / "passive_ieee123.json",
        "hif_fusion_realistic_passive_ieee34.json": RES / "hif_fusion_realistic" / "passive_ieee34.json",
        "hif_fusion_realistic_active_ieee123.json": RES / "hif_fusion_realistic" / "active_ieee123.json",
        "hif_fusion_realistic_active_ieee34.json": RES / "hif_fusion_realistic" / "active_ieee34.json",
        "hif_fusion_realistic_conformal_hif.json": RES / "hif_fusion_realistic" / "conformal_hif.json",
        "hif_fusion_realistic_summary.json": RES / "hif_fusion_realistic" / "summary.json",
    }
    # active_grid_ieee37/, hif_fusion/, and hif_fusion_realistic/ reuse shared file names (dataset_summary.json, ...), so their
    # copies are published under prefixed names and checked only through extra_pub below, never by bare name.
    for pub in (ROOT / "docs" / "data").iterdir():
        for src in (RES / pub.name, RES / "error_analysis" / pub.name, RES / "hourly" / pub.name,
                    RES / "transfer" / pub.name, RES / "active_grid" / pub.name,
                    ROOT / "exports" / pub.name):
            if src.exists() and not _same_text(src, pub):
                stale.append(pub.name)
    for name, src in extra_pub.items():
        pub = ROOT / "docs" / "data" / name
        if src.exists() and (not pub.exists() or not _same_text(src, pub)):
            if name not in stale:
                stale.append(name)
    models = ROOT / "docs" / "models"
    for pub in (models.glob("*.glb") if models.exists() else []):
        src = ROOT / "exports" / pub.name
        if not src.exists() or not _same_text(src, pub):
            stale.append("models/" + pub.name)
    drawings = ROOT / "docs" / "drawings"
    for pub in (drawings.glob("*.pdf") if drawings.exists() else []):
        src = ROOT / "exports" / f"drawing_{pub.name}"
        if not src.exists() or not _same_text(src, pub):
            stale.append("drawings/" + pub.name)
    report(not stale, "fresh", "docs/data copies match results/" if not stale else
           f"docs/data/{', '.join(stale)} differ from results/: python -m shf.dashboard")


def check_links() -> None:
    bad = []
    for rel in PROSE:
        base = (ROOT / rel).parent
        for target in re.findall(r"\]\(([^)\s]+)\)", read(rel)):
            if re.match(r"[a-z]+:", target) or target.startswith("#"):
                continue
            path = target.split("#")[0]
            if path and not (base / path).exists():
                bad.append(f"{rel} -> {target}")
    report(not bad, "links", "all relative links resolve" if not bad else "broken: " + "; ".join(bad))


SECRET = re.compile(r"(sk-ant-[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9]{32,}|gh[pousr]_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}"
                    r"|AIza[0-9A-Za-z_-]{35}|KGAT_[A-Za-z0-9_-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")


def check_secrets() -> None:
    try:
        files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        report(False, "secrets", "git not available; cannot list tracked files", warn=True)
        return
    blocked_names = [f for f in files if f == ".env" or f.endswith("/.env") or f == "kaggle.json"
                     or f.endswith("/kaggle.json") or f.startswith(".kaggle/")]
    report(not blocked_names, "secrets", ".env and Kaggle credentials are not tracked" if not blocked_names else
           f"sensitive credential file tracked: {', '.join(blocked_names)}")
    hits = []
    for rel in files:
        p = ROOT / rel
        if p.suffix in {".gz", ".png", ".jpg", ".pkl", ".ipynb"} or not p.is_file() or p.stat().st_size > 5_000_000:
            continue
        try:
            if SECRET.search(p.read_text(encoding="utf-8", errors="ignore")):
                hits.append(rel)
        except OSError:
            pass
    report(not hits, "secrets", "no key-like strings in tracked files" if not hits else f"possible key in {', '.join(hits)}")


def check_provenance() -> None:
    """Every number must come from a real run: result files must match the hash their run recorded."""
    from shf import provenance
    v = provenance.verify()
    report(not v["changed"], "provenance", "result files match the runs that wrote them" if not v["changed"] else
           "edited after their run (re-run the script, never edit results/ by hand): " + ", ".join(v["changed"]))
    report(not v["missing"], "provenance", "every recorded result file is present" if not v["missing"] else
           "recorded but missing: " + ", ".join(v["missing"]))
    if v["unrecorded"]:
        report(None, "provenance", f"{len(v['unrecorded'])} result files have no run record yet "
               "(re-run the script that writes them): " + ", ".join(v["unrecorded"][:6])
               + (" ..." if len(v["unrecorded"]) > 6 else ""), warn=True)


def check_workflow() -> None:
    from shf import assets
    missing = [f for f in assets.FOLDERS if not (ROOT / f / "README.md").exists()]
    report(not missing, "workflow", "app folders present" if not missing else
           f"missing folder or README: {', '.join(missing)} (see workflow.toml)")
    try:
        items = assets.load()
    except ValueError as ex:
        report(False, "workflow", f"workflow.toml: {ex}")
        return
    if not items:
        report(True, "workflow", "workflow.toml lists no app exports yet")
    reg = assets.registered()
    for a in items:
        ok, msg = assets.status(a, ROOT, reg)
        report(bool(ok), "workflow", msg, warn=ok is None)   # None = planned, not done yet
    from shf import cad   # the DXF for AutoCAD must be drawn from the current results
    drawn = cad.drawn_from()
    if drawn is None:
        report(False, "workflow", "cad/feeder_oneline.dxf is missing: python scripts/export_oneline_dxf.py", warn=True)
    else:
        same = drawn == cad.input_sha256()
        report(same, "workflow", "cad/feeder_oneline.dxf is drawn from the current results" if same else
               "cad/feeder_oneline.dxf is from older results: python scripts/export_oneline_dxf.py")
    extra = sorted(set(reg) - {a["id"] for a in items})
    report(not extra, "workflow", "registered.json matches workflow.toml" if not extra else
           f"exports/registered.json has ids not in workflow.toml: {', '.join(extra)}")


def check_apis() -> None:
    from shf import apis
    try:
        rows = apis.registry()
    except Exception as ex:  # noqa: BLE001
        report(False, "apis", f"config/apis.md: {ex}")
        return
    bad_status = [r["Name"] for r in rows if r["Status"] not in apis.STATUSES]
    report(not bad_status, "apis", f"{len(rows)} registered" + (f"; bad status in {bad_status} (use planned/active/off)" if bad_status else ""))
    example = set(re.findall(r"^([A-Z0-9_]+)=", read(".env.example"), re.M))
    reg_vars = {r["Env var"] for r in rows}
    report(reg_vars == example, "apis", ".env.example matches the registry" if reg_vars == example else
           f".env.example and config/apis.md differ: only in registry {sorted(reg_vars - example)}, only in .env.example {sorted(example - reg_vars)}")
    names = {r["Name"].lower(): r for r in rows}
    code = [p for p in ROOT.rglob("*.py") if not {".venv", "harness", "tests", "archive", "dist", "ops", ".git"} & set(p.parts)]
    unknown, raw = [], []
    for p in code:
        text = p.read_text(encoding="utf-8", errors="ignore")
        unknown += [f"{p.name}: {n}" for n in re.findall(r"apis\.key\(\s*[\"']([^\"']+)", text) if n.lower() not in names]
        if p.name != "apis.py" and re.search(r"(environ|getenv)\W+[\"'][A-Z_]*(KEY|TOKEN|SECRET)", text):
            raw.append(p.name)
    report(not unknown, "apis", "code only uses registered APIs" if not unknown else f"not in config/apis.md: {unknown}")
    report(not raw, "apis", "keys are read only through shf.apis" if not raw else
           f"{raw} read a key straight from the environment; use shf.apis.key()", warn=True)


READ_GUIDE_PAGES = ["docs/summary/index.html", "docs/study/index.html", "docs/hif-sensor/index.html"]
SCRIPT_PAGES = ["docs/index.html", "docs/hif-sensor/index.html", "docs/summary/index.html", "docs/study/index.html",
                "docs/model/index.html", "docs/monitor/index.html", "docs/lab/index.html"]


def check_readguide() -> None:
    """AGENTS.md rule 9 on the pages whose figures are in the HTML: a <figure> holds a .howread box, or one follows
    right after it. (The report, model, monitor and lab pages draw theirs in script; checked by opening them.)"""
    for rel in READ_GUIDE_PAGES:
        html = read(rel)
        miss = []
        for m in re.finditer(r"<figure\b([^>]*)>(.*?)</figure>", html, re.S):
            after = html[m.end():m.end() + 400]
            if "howread" in m.group(2) or re.match(r'\s*(?:<!--.*?-->\s*)*<div class="howread', after, re.S):
                continue
            fid = re.search(r'id="([^"]+)"', m.group(1))
            miss.append(fid.group(1) if fid else f"figure at char {m.start()}")
        report(not miss, "readguide", f"{rel}: every figure has a How to read box" if not miss
               else f"{rel}: {len(miss)} figure(s) without a How to read box ({', '.join(miss[:4])}); add one (AGENTS.md rule 9)")


def check_scripts() -> None:
    """Every inline <script> (not JSON data) of the built pages parses. A Vietnamese text edit once renamed a JS
    variable inside the report template; this catches that before a reader does."""
    node = shutil.which("node")
    if not node:
        report(True, "scripts", "inline scripts not parsed: node is not installed on this machine")
        return
    for rel in SCRIPT_PAGES:
        html = read(rel)
        bad = []
        for i, m in enumerate(re.finditer(r"<script(?![^>]*\bsrc=)([^>]*)>(.*?)</script>", html, re.S)):
            if "json" in m.group(1).lower() or not m.group(2).strip():
                continue
            with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
                f.write(m.group(2))
            try:
                r = subprocess.run([node, "--check", f.name], capture_output=True, text=True, encoding="utf-8")
            finally:
                Path(f.name).unlink(missing_ok=True)
            if r.returncode:
                err = next((ln for ln in r.stderr.splitlines() if "Error" in ln), r.stderr.strip()[:120])
                bad.append(f"script {i}: {err}")
        report(not bad, "scripts", f"{rel}: inline scripts parse" if not bad else f"{rel}: {'; '.join(bad[:2])}")


def check_appendonly() -> None:
    """The Kaggle pull log and the number-change history only grow: every entry committed at HEAD is still there,
    unchanged and in the same place."""
    for rel in ("harness/kaggle_runs.json", "harness/numbers_history.json"):
        cur = json.loads(read(rel)) if (ROOT / rel).exists() else None
        r = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            report(cur is not None, "appendonly", f"{rel}: new file, {len(cur or [])} entries" if cur is not None
                   else f"{rel} is missing")
            continue
        head = json.loads(r.stdout)
        ok = cur is not None and cur[:len(head)] == head
        report(ok, "appendonly", f"{rel}: {len(head)} committed entries kept, {len(cur) - len(head)} added" if ok
               else f"{rel}: an entry committed at HEAD was changed or removed; restore it (only add new entries)")


def check_numbers() -> None:
    """NUMBERS.md is the list a session reads before quoting a number; it must match results/ exactly."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("key_numbers", ROOT / "scripts" / "key_numbers.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(mod)
    path = ROOT / "NUMBERS.md"
    ok = path.exists() and path.read_text(encoding="utf-8").replace("\r\n", "\n") == mod.render()
    report(ok, "numbers", "NUMBERS.md matches the results" if ok else "NUMBERS.md is stale: python scripts/key_numbers.py")


# a number worth tracing: thousands with commas, a decimal point, or a percent sign (plain integers are counts,
# ids, bus numbers and years); not part of a word, a path or a version string
PLAN_NUM = re.compile(r"(?<![\w.,\-/])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d+)(%?)(?![\w/]|\.\d)")


def _value_texts(v: float) -> set[str]:
    """Every way a result value is usually written: 0 to 4 decimals, with or without thousands commas, and as a
    percentage when it is a share."""
    out = {repr(v)}
    for d in range(5):
        out |= {f"{v:.{d}f}", f"{v:,.{d}f}"}
        if abs(v) <= 1.5:
            out |= {f"{100 * v:.{d}f}%", f"{100 * v:.{d}f}"}
    return out


def plan_numbers(plan: Path) -> tuple[list[tuple[int, str]], int]:
    """Numbers in a research PLAN that equal no value in the result files the PLAN itself cites or in
    shf/config.py; also returns how many numbers were looked at."""
    body = plan.read_text(encoding="utf-8")
    vals: set[str] = set()

    def walk(o) -> None:
        if isinstance(o, dict):
            for x in o.values():
                walk(x)
        elif isinstance(o, list):
            for x in o:
                walk(x)
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            vals.update(_value_texts(float(o)))

    cited: set[Path] = set()
    for rel in set(re.findall(r"((?:hif_sensor/)?results/[\w./\-]*)", body)):
        p = ROOT / rel.rstrip("./")
        if p.is_file() and p.suffix in (".json", ".csv"):
            cited.add(p)
        elif p.is_dir() and p.name != "results" and "provenance" not in p.parts:   # a cited folder: its own files
            cited |= {q for q in p.iterdir() if q.suffix in (".json", ".csv")}
    for p in sorted(cited):
        if p.suffix == ".json":
            walk(json.loads(p.read_text(encoding="utf-8")))
        else:
            for row in csv.reader(open(p, encoding="utf-8")):
                for c in row:
                    try:
                        vals.update(_value_texts(float(c)))
                    except ValueError:
                        pass
    import ast
    for node in ast.walk(ast.parse((ROOT / "shf" / "config.py").read_text(encoding="utf-8"))):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            vals.update(_value_texts(float(node.value)))
    untraced, seen = [], 0
    for i, line in enumerate(body.splitlines(), 1):
        if line.lstrip().startswith("#"):
            continue                                            # headings: section numbers
        clean = re.sub(r"\]\([^)]*\)", "]", line)              # link targets
        clean = re.sub(r"`([^`]*)`", lambda c: " " if re.search(r"\w/\w|[\\_=]", c.group(1)) else f" {c.group(1)} ",
                       clean)                                   # drop code spans with paths, keys or assignments
        clean = re.sub(r"(?:arXiv|doi\.org/|arxiv\.org/abs/)\s*\S+", "", clean, flags=re.I)
        for m in PLAN_NUM.finditer(clean):
            num, pc = m.groups()
            if "." not in num and "," not in num and not pc:
                continue
            seen += 1
            if not ({num + pc, num.replace(",", "") + pc} & vals):
                untraced.append((i, num + pc))
    return untraced, seen


def check_plan_numbers() -> None:
    """Numbers in research/*/PLAN.md: each one must equal a value in a result file that PLAN cites (or in
    shf/config.py), or be listed with its reason in harness/plan_numbers.toml. This catches a number typed into a
    plan that no file holds (corrections log, AGENTS.md); it cannot tell whether a traced number is the right one."""
    known = tomllib.loads(read("harness/plan_numbers.toml")).get("plan", {})
    for plan in sorted((ROOT / "research").glob("*/PLAN.md")):
        name = plan.parent.name
        untraced, seen = plan_numbers(plan)
        listed = known.get(name, {})
        new = [f"L{i} {t}" for i, t in untraced if t not in listed]
        gone = sorted(set(listed) - {t for _, t in untraced})
        report(not new and not gone, "plannums",
               f"research/{name}/PLAN.md: {seen} numbers, {seen - len(untraced)} equal a value in its cited result "
               f"files or shf/config.py, {len(untraced)} listed in harness/plan_numbers.toml" if not new and not gone
               else f"research/{name}/PLAN.md: " + "; ".join(
                   ([f"{len(new)} number(s) in no cited result file ({', '.join(new[:6])}): cite the file it comes "
                     "from, fix the number, or list it in harness/plan_numbers.toml with the reason"] if new else [])
                   + ([f"listed but no longer in the plan: {gone[:6]}; remove from harness/plan_numbers.toml"]
                      if gone else [])))


COUNT_FILES = ["README.md", "AGENTS.md", *sorted(f"docs/vi/{p.name}" for p in (ROOT / "docs" / "vi").glob("*.md"))]
_N = r"(?<![\w.,-])(\d+)(?:\*\*|`)?\s+"
COUNT_MANIFESTS = re.compile(_N + r"(?:Tier-2\s+)?(?:SHA-256\s+)?manifests?\b")
COUNT_FILES_PAIR = re.compile(_N + r"(?:Tier-2\s+)?(?:SHA-256\s+)?manifests?(?:\s+SHA-256)?[^\w\n]{0,6}(?:covering\s+|cho\s+)?"
                              r"(?:\*\*|`)?(\d+)(?:\*\*|`)?\s+(?:recorded\s+)?(?:result\s+)?files?\b")
COUNT_TESTS = [re.compile(_N + r"Tier-2(?:\s+(?:unit|pytest))?\s+tests"), re.compile(_N + r"Tier-2\s+\+"),
               re.compile(_N + r"bài (?:pytest|kiểm thử)[^|\n]{0,25}Tầng 2")]


def check_counts(tests_passed: int | None) -> None:
    """Counts written in the guides: Tier-2 run records and result files (shf.provenance) and Tier-2 pytest tests
    (the summary of this run's pytest, only with --tests). Every copy must equal the count, not just one of them."""
    from shf import provenance
    rows = provenance.ledger()
    man, files = len(rows), sum(r["file_count"] for r in rows)
    bad = []
    for rel in COUNT_FILES:
        if not (ROOT / rel).exists():
            continue
        for i, line in enumerate(read(rel).splitlines(), 1):
            bad += [f"{rel}:{i} '{m.group(0).strip()}' (now {man})" for m in COUNT_MANIFESTS.finditer(line)
                    if int(m.group(1)) != man]
            bad += [f"{rel}:{i} '{m.group(0).strip()}' (now {files} files)" for m in COUNT_FILES_PAIR.finditer(line)
                    if int(m.group(2)) != files]
            if tests_passed is not None:
                bad += [f"{rel}:{i} '{m.group(0).strip()}' (now {tests_passed} tests)" for pat in COUNT_TESTS
                        for m in pat.finditer(line) if int(m.group(1)) != tests_passed]
    report(not bad, "counts", f"{man} run records / {files} result files"
           + (f" / {tests_passed} Tier-2 tests" if tests_passed is not None else "")
           + " as stated in the guides" if not bad else "stale count: " + "; ".join(bad[:5]))


def check_privacy() -> None:
    """Block personal info, local machine paths, private notes, and leaked credentials."""
    from scripts import privacy_audit
    findings = privacy_audit.audit()
    report(not findings, "privacy",
           "no personal info, local paths, or private files exposed" if not findings
           else f"{len(findings)} privacy leak(s): " + "; ".join(findings[:3]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", action="store_true", help="also run pytest")
    ap.add_argument("-v", "--verbose", action="store_true", help="list passing checks too")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    spec = tomllib.loads(read("harness/facts.toml"))
    ns = namespace()
    check_facts(spec, ns)
    check_forbidden(spec)
    check_fresh(ns)
    check_links()
    check_secrets()
    check_privacy()
    check_apis()
    check_workflow()
    check_provenance()
    check_readguide()
    check_scripts()
    check_numbers()
    check_appendonly()
    check_plan_numbers()
    if args.tests:
        t = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, capture_output=True, text=True)
        last = (t.stdout.strip().splitlines() or ["no output"])[-1]
        report(t.returncode == 0, "tests", last)
        passed = re.search(r"(\d+) passed", last)
        check_counts(int(passed.group(1)) if passed and t.returncode == 0 else None)
    else:
        check_counts(None)
    for st, check, detail in results:
        if st != "PASS" or args.verbose:
            print(f"{st}  {check:<9} {detail}")
    n = {s: sum(r[0] == s for r in results) for s in ("PASS", "WARN", "FAIL")}
    print(f"\n{n['PASS']} passed, {n['WARN']} warnings, {n['FAIL']} failed"
          + ("" if args.verbose else "  (add -v to list the passing checks)"))
    return 1 if n["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
